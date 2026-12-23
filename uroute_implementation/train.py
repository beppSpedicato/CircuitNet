"""Meta-training script for URoute (Algorithm 1 + Aim + Hydra).

Mirrors drc_prediction/train.py conventions (CosineRestartLr, Aim Run/contexts,
model_iters_<K>.pth checkpoints, Hydra CLI) while adding:
  - Episodic & Importance Sampling-Based Meta-Learning (URoute Section IV.C)
  - Separate query/support encoding with Cross-Matching Modules
  - Unweighted per-task loss history + normalized IS weights E[w_t] = 1
  - Validation on train_val.csv (d_v) conditioned on train_support.csv (d_s)
  - Per-task Aim logging and model_best.pth tracking
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from math import cos, pi
import os
import os.path as osp
import random
from typing import Dict, List, Optional, Tuple

from aim import Run
import hydra
import numpy as np
import omegaconf
from omegaconf import OmegaConf
import torch
import torch.optim as optim
from tqdm import tqdm

from datasets.build_dataset import build_eval_loader, build_train_episodes
from datasets.uroute_dataset import validate_channel_config
from models.build_model import build_model
from utils.importance_sampler import TaskImportanceSampler
from utils.losses import build_loss, per_sample_loss
from utils.metrics import build_metric
from utils.seed import set_random_seed


def resolve_device(CFG: dict) -> torch.device:
    if CFG.get("cpu", False) or not torch.cuda.is_available():
        return torch.device("cpu")
    gpu_id = int(CFG.get("gpu_id", CFG.get("gpu", 0)))
    torch.cuda.set_device(gpu_id)
    return torch.device(f"cuda:{gpu_id}")


def save_checkpoint(
    model: torch.nn.Module,
    sampler: TaskImportanceSampler,
    iter_num: int,
    epoch: int,
    save_path: str,
    run: Run,
    filename: Optional[str] = None,
) -> str:
    os.makedirs(save_path, exist_ok=True)
    name = filename if filename else f"model_iters_{iter_num}.pth"
    out_path = osp.join(save_path, name)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "iter_num": iter_num,
            "epoch": epoch,
            "sampler_state": sampler.state_dict(),
        },
        out_path,
    )
    run.log_info(f"Checkpoint saved to {out_path}")
    return out_path


class CosineRestartLr:
    """Cosine restart LR scheduler matching drc_prediction/train.py."""

    def __init__(
        self,
        base_lr,
        periods,
        restart_weights=None,
        min_lr=None,
        min_lr_ratio=None,
    ):
        self.periods = list(periods)
        self.min_lr = min_lr
        self.min_lr_ratio = min_lr_ratio
        self.restart_weights = [1] if restart_weights is None else list(restart_weights)
        self.cumulative_periods = [
            sum(self.periods[: i + 1]) for i in range(len(self.periods))
        ]
        self.base_lr = base_lr

    def annealing_cos(
        self, start: float, end: float, factor: float, weight: float = 1.0
    ) -> float:
        cos_out = cos(pi * factor) + 1.0
        return end + 0.5 * weight * (start - end) * cos_out

    def get_position_from_periods(self, iteration: int, cumulative_periods):
        for i, period in enumerate(cumulative_periods):
            if iteration < period:
                return i
        raise ValueError(
            f"Current iteration {iteration} exceeds cumulative_periods {cumulative_periods}"
        )

    def get_lr(self, iter_num: int, base_lr: float) -> float:
        target_lr = self.min_lr if self.min_lr is not None else 0.0
        idx = self.get_position_from_periods(iter_num, self.cumulative_periods)
        current_weight = self.restart_weights[idx]
        nearest_restart = 0 if idx == 0 else self.cumulative_periods[idx - 1]
        current_period = self.periods[idx]
        alpha = min((iter_num - nearest_restart) / current_period, 1.0)
        return self.annealing_cos(base_lr, target_lr, alpha, current_weight)

    def _set_lr(self, optimizer, lr_groups) -> None:
        if isinstance(optimizer, dict):
            for k, opt in optimizer.items():
                for param_group, lr in zip(opt.param_groups, lr_groups[k]):
                    param_group["lr"] = lr
        else:
            for param_group, lr in zip(optimizer.param_groups, lr_groups):
                param_group["lr"] = lr

    def get_regular_lr(self, iter_num: int) -> List[float]:
        return [self.get_lr(iter_num, _base_lr) for _base_lr in self.base_lr]

    def set_init_lr(self, optimizer) -> None:
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        self.base_lr = [group["initial_lr"] for group in optimizer.param_groups]


def validate(
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    metrics: Dict[str, object],
    val_loader,
    device: torch.device,
) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, Dict[str, float]]]:
    """Evaluate URoute on ``val_loader`` strictly under ``torch.no_grad()``.

    Returns:
        ``(avg_loss, avg_metrics, per_task_loss, per_task_metrics)``
    """
    model.eval()
    metric_sums = {k: 0.0 for k in metrics}
    metric_counts = {k: 0 for k in metrics}
    loss_sum = 0.0
    n_total = 0

    task_loss_sum: Dict[str, float] = defaultdict(float)
    task_loss_cnt: Dict[str, int] = defaultdict(int)
    task_metric_sum: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    task_metric_cnt: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with torch.no_grad():
        for query_x, query_y, support_x, support_y, _, task_names in val_loader:
            query_x = query_x.to(device, non_blocking=True)
            query_y = query_y.to(device, non_blocking=True)
            support_x = support_x.to(device, non_blocking=True)
            support_y = support_y.to(device, non_blocking=True)

            prediction = model(query_x, support_x, support_y)
            val_loss_v = float(loss_fn(prediction, query_y).item())
            loss_sum += val_loss_v
            n_total += 1

            task_name = task_names[0]
            task_loss_sum[task_name] += val_loss_v
            task_loss_cnt[task_name] += 1

            pred_cpu = prediction.squeeze(1).detach().cpu()
            tgt_cpu = query_y.detach().cpu()
            for name, fn in metrics.items():
                v = float(fn(tgt_cpu, pred_cpu))
                if np.isfinite(v):
                    metric_sums[name] += v
                    metric_counts[name] += 1
                    task_metric_sum[task_name][name] += v
                    task_metric_cnt[task_name][name] += 1

    avg_loss = loss_sum / n_total if n_total > 0 else float("nan")
    avg_metrics = {
        k: (metric_sums[k] / metric_counts[k] if metric_counts[k] > 0 else float("nan"))
        for k in metrics
    }
    per_task_loss = {
        t: task_loss_sum[t] / task_loss_cnt[t] for t in sorted(task_loss_cnt.keys())
    }
    per_task_metrics = {
        t: {
            k: (
                task_metric_sum[t][k] / task_metric_cnt[t][k]
                if task_metric_cnt[t][k] > 0
                else float("nan")
            )
            for k in metrics
        }
        for t in sorted(task_loss_cnt.keys())
    }

    model.train()
    return avg_loss, avg_metrics, per_task_loss, per_task_metrics


def _require_split_file(path: str, label: str) -> None:
    if not osp.exists(path):
        raise FileNotFoundError(
            f"Missing {label} CSV at {path!r}. "
            f"Run `python preprocess_scripts/partition_tasks.py` first."
        )


def _write_manifest(CFG: dict) -> None:
    manifest = {"config": CFG, "split_summary": None}
    summary_path = CFG.get("split_summary_path")
    if summary_path and osp.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as fin:
            manifest["split_summary"] = json.load(fin)
    out_path = osp.join(CFG["save_path"], "train_split_manifest.json")
    with open(out_path, "w", encoding="utf-8") as fout:
        json.dump(manifest, fout, indent=2)


def run_train(CFG: dict) -> None:
    run = Run(experiment=CFG.get("experiment_name", "uroute_drc_train"))
    try:
        run["hparams"] = CFG
        if CFG.get("tag"):
            run.add_tag(str(CFG["tag"]))

        seed = CFG.get("seed", 42)
        if seed is not None:
            set_random_seed(int(seed))
        py_rng = random.Random(int(seed) if seed is not None else 42)

        validate_channel_config(
            int(CFG.get("in_channels", 4)), CFG.get("feature_channels", None)
        )

        os.makedirs(CFG["save_path"], exist_ok=True)
        _write_manifest(CFG)

        _require_split_file(CFG["ann_file_train_support"], "train_support")
        _require_split_file(CFG["ann_file_train_query"], "train_query")
        if CFG.get("ann_file_train_val"):
            _require_split_file(CFG["ann_file_train_val"], "train_val")

        device = resolve_device(CFG)
        print(f"===> Using device: {device}")

        print("===> Loading episode datasets")
        train_episodes = build_train_episodes(CFG)
        print(
            f"===> Train tasks ({len(train_episodes.task_names)}): "
            f"{train_episodes.task_names}"
        )

        val_loader = None
        if CFG.get("ann_file_train_val"):
            val_opt = dict(CFG)
            val_opt["ann_file_support"] = CFG["ann_file_train_support"]
            val_opt["ann_file_query"] = CFG["ann_file_train_val"]
            val_opt["support_mode"] = "per_query"
            val_opt["support_split_id"] = 0
            val_opt["design_name_target"] = None
            val_opt["max_samples"] = CFG.get("val_max_samples", None)
            val_loader = build_eval_loader(val_opt)
            print(f"===> Validation queries: {len(val_loader.dataset)}")

        print("===> Building URoute model")
        model_opt = dict(CFG)
        model_opt["test_mode"] = False
        model = build_model(model_opt).to(device)

        loss_fn = build_loss(CFG)
        eval_metric_names = list(CFG.get("eval_metric", ["NRMS", "SSIM"]))
        metrics = {k: build_metric(k) for k in eval_metric_names}

        optimizer = optim.AdamW(
            model.parameters(),
            lr=float(CFG["lr"]),
            betas=(0.9, 0.999),
            weight_decay=float(CFG.get("weight_decay", 1e-4)),
        )

        max_iters = int(CFG["max_iters"])
        cosine_lr = CosineRestartLr(
            CFG["lr"], [max_iters], [1], float(CFG.get("min_lr", 1e-7))
        )
        cosine_lr.set_init_lr(optimizer)

        sampler = TaskImportanceSampler(
            task_names=train_episodes.task_names,
            mode=str(CFG.get("sampling_mode", "importance")),
            gamma=float(CFG.get("is_gamma", 0.01)),
            history_len=int(CFG.get("is_history_len", 10)),
            score_mode=str(CFG.get("is_score_mode", "rms")),
            seed=int(seed) if seed is not None else 42,
        )

        batch_size = int(CFG.get("batch_size", 4))
        print_freq = int(CFG.get("print_freq", 100))
        save_freq = int(CFG.get("save_freq", 5000))
        eval_freq_epochs = int(CFG.get("eval_freq_epochs", 10))
        task_log_freq = int(CFG.get("task_log_freq", 50))
        grad_clip = CFG.get("grad_clip", None)
        early_stop_patience = CFG.get("early_stop_patience", None)
        num_workers = int(CFG.get("num_workers", 4))

        iter_num = 0
        epoch = 0
        best_val_loss = float("inf")
        bad_evals = 0
        stop_early = False

        executor = (
            ThreadPoolExecutor(max_workers=num_workers)
            if num_workers > 1 and batch_size > 1
            else None
        )
        try:
            model.train()
            while iter_num < max_iters and not stop_early:
                epoch_loss_sum = 0.0
                steps_in_epoch = 0
                remaining = max_iters - iter_num
                bar_total = min(print_freq, remaining)

                with tqdm(total=bar_total, desc=f"Epoch {epoch}") as bar:
                    while steps_in_epoch < print_freq and iter_num < max_iters:
                        task_indices = sampler.sample_tasks(batch_size)
                        specs = [
                            train_episodes.sample_episode_spec(t_idx, py_rng)
                            for t_idx in task_indices
                        ]
                        qx, qy, sx, sy, batch_task_ids = train_episodes.load_batch(
                            specs, py_rng, executor=executor
                        )
                        qx = qx.to(device, non_blocking=True)
                        qy = qy.to(device, non_blocking=True)
                        sx = sx.to(device, non_blocking=True)
                        sy = sy.to(device, non_blocking=True)

                        regular_lr = cosine_lr.get_regular_lr(iter_num)
                        cosine_lr._set_lr(optimizer, regular_lr)

                        optimizer.zero_grad()
                        pred = model(qx, sx, sy)
                        raw_losses = per_sample_loss(loss_fn, pred, qy)

                        is_weights = torch.tensor(
                            [sampler.get_weight(t) for t in batch_task_ids],
                            dtype=raw_losses.dtype,
                            device=device,
                        )
                        weighted_loss = (raw_losses * is_weights).mean()
                        weighted_loss.backward()

                        if grad_clip is not None:
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), float(grad_clip)
                            )
                        optimizer.step()

                        # Update importance sampler with UNWEIGHTED per-task losses
                        raw_losses_list = raw_losses.detach().cpu().tolist()
                        for t_idx, raw_v in zip(batch_task_ids, raw_losses_list):
                            sampler.update(t_idx, raw_v)

                        raw_mean = float(raw_losses.detach().mean().item())
                        epoch_loss_sum += raw_mean
                        steps_in_epoch += 1

                        run.track(
                            value=raw_mean,
                            name="Pixel Loss",
                            context={"subset": "global"},
                            step=iter_num,
                        )
                        run.track(
                            value=float(weighted_loss.detach().item()),
                            name="Weighted Loss",
                            context={"subset": "global"},
                            step=iter_num,
                        )
                        run.track(
                            value=float(regular_lr[0]),
                            name="Learning Rate",
                            context={"subset": "global"},
                            step=iter_num,
                        )

                        if task_log_freq > 0 and (iter_num % task_log_freq == 0):
                            probs_dict = sampler.get_probs_dict()
                            losses_dict = sampler.get_mean_losses_dict()
                            for t_name in train_episodes.task_names:
                                run.track(
                                    value=probs_dict[t_name],
                                    name="Task Prob",
                                    context={"subset": "train", "task": t_name},
                                    step=iter_num,
                                )
                                run.track(
                                    value=losses_dict[t_name],
                                    name="Task Loss",
                                    context={"subset": "train", "task": t_name},
                                    step=iter_num,
                                )

                        iter_num += 1
                        bar.update(1)

                avg_epoch_loss = epoch_loss_sum / max(steps_in_epoch, 1)
                print(
                    f"===> Iters[{iter_num}]({iter_num}/{max_iters}): "
                    f"Loss: {avg_epoch_loss:.6f}"
                )
                run.track(
                    value=avg_epoch_loss,
                    name="Epoch Loss",
                    context={"subset": "global"},
                    step=epoch,
                )

                if save_freq > 0 and (iter_num % save_freq == 0 or iter_num == max_iters):
                    save_checkpoint(
                        model, sampler, iter_num, epoch, CFG["save_path"], run
                    )

                if (
                    val_loader is not None
                    and eval_freq_epochs > 0
                    and (epoch % eval_freq_epochs == 0 or iter_num == max_iters)
                ):
                    val_loss, val_metrics, val_task_loss, val_task_metrics = validate(
                        model, loss_fn, metrics, val_loader, device
                    )
                    run.track(
                        value=val_loss,
                        name="Val Pixel Loss",
                        context={"subset": "val"},
                        step=epoch,
                    )
                    for k, v in val_metrics.items():
                        if np.isfinite(v):
                            run.track(
                                value=v,
                                name=f"Val {k}",
                                context={"subset": "val"},
                                step=epoch,
                            )
                    for t_name, t_loss in val_task_loss.items():
                        run.track(
                            value=t_loss,
                            name="Val Pixel Loss",
                            context={"subset": "val", "task": t_name},
                            step=epoch,
                        )
                        for k, v in val_task_metrics[t_name].items():
                            if np.isfinite(v):
                                run.track(
                                    value=v,
                                    name=f"Val {k}",
                                    context={"subset": "val", "task": t_name},
                                    step=epoch,
                                )

                    metrics_str = " ".join(
                        f"{k}:{v:.4f}" for k, v in val_metrics.items()
                    )
                    print(
                        f"===> Val[epoch {epoch}]: loss {val_loss:.6f} {metrics_str}"
                    )

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        bad_evals = 0
                        save_checkpoint(
                            model,
                            sampler,
                            iter_num,
                            epoch,
                            CFG["save_path"],
                            run,
                            filename="model_best.pth",
                        )
                    else:
                        bad_evals += 1
                        if (
                            early_stop_patience is not None
                            and bad_evals >= int(early_stop_patience)
                        ):
                            print(
                                f"===> Early stopping triggered after {bad_evals} "
                                f"evaluations without validation improvement."
                            )
                            stop_early = True

                epoch += 1
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
    finally:
        run.close()


@hydra.main(
    version_base=None, config_path="./config", config_name="uroute_train_merged"
)
def train(CFG: omegaconf.dictconfig.DictConfig):
    cfg_dict = OmegaConf.to_container(CFG, resolve=True)
    run_train(cfg_dict)


if __name__ == "__main__":
    train()
