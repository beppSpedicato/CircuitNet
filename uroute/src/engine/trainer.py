"""Meta-training engine for URoute with Importance Sampling and Aim logging."""

from __future__ import annotations

from contextlib import nullcontext
import logging
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from omegaconf import DictConfig

from src.datasets import CircuitNetDRCMetaDataset, ImportanceSamplingTaskManager
from src.utils import (
    AimLogger,
    DistributedInfo,
    aggregate_design_metrics,
    compute_drc_metrics,
    load_checkpoint,
    save_checkpoint,
    select_optimal_threshold,
)

logger = logging.getLogger(__name__)


def _build_optimizer(model: nn.Module, opt_cfg: DictConfig) -> torch.optim.Optimizer:
    name = str(opt_cfg.name).strip().lower()
    lr = float(opt_cfg.lr)
    weight_decay = float(opt_cfg.weight_decay)
    betas = tuple(float(b) for b in opt_cfg.betas)

    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    raise ValueError(f"Unsupported optimizer name={opt_cfg.name!r}. Expected 'adamw' or 'adam'.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: DictConfig,
    max_iterations: int,
) -> torch.optim.lr_scheduler._LRScheduler:
    name = str(sched_cfg.name).strip().lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(max_iterations)),
            eta_min=float(sched_cfg.eta_min),
        )
    raise ValueError(f"Unsupported scheduler name={sched_cfg.name!r}. Expected 'cosine'.")


class Trainer:
    """Runs episodic meta-training, periodic validation on ``d_v``, and checkpointing."""

    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        dataset: CircuitNetDRCMetaDataset,
        sampler: ImportanceSamplingTaskManager,
        aim_logger: AimLogger,
        device: torch.device,
        dist_info: Optional[DistributedInfo] = None,
    ) -> None:
        self.cfg = cfg
        self.dist_info = dist_info if dist_info is not None else DistributedInfo()
        self.is_distributed = bool(self.dist_info.is_distributed)
        self.rank = int(self.dist_info.rank)
        self.local_rank = int(self.dist_info.local_rank)
        self.world_size = int(self.dist_info.world_size)
        self.is_main_process = bool(self.dist_info.is_main_process)

        self.raw_model = model.to(device)
        self.dataset = dataset
        self.sampler = sampler
        self.aim_logger = aim_logger
        self.device = device

        self.max_iterations = int(cfg.train.max_iterations)
        self.tasks_per_step = int(cfg.train.tasks_per_step)
        if self.tasks_per_step < self.world_size:
            raise ValueError(
                f"train.tasks_per_step ({self.tasks_per_step}) must be >= "
                f"world_size ({self.world_size}) for DDP training."
            )
        self.queries_per_task = int(cfg.train.queries_per_task)
        self.num_shots = int(cfg.dataset.num_shots_train)
        self.grad_clip_norm = float(cfg.train.grad_clip_norm)
        self.eval_interval = int(cfg.train.eval_interval)
        self.log_interval = int(cfg.train.log_interval)
        self.save_interval = int(cfg.train.save_interval)
        self.augment_enabled = bool(cfg.dataset.augmentation.enabled)

        # Distinct per-rank RNG so DDP ranks draw different episodes/augmentations
        self.episode_rng = random.Random(int(cfg.seed) + 10007 * self.rank)

        self.checkpoint_dir = Path(str(cfg.paths.checkpoint_dir))
        if self.is_main_process:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = _build_optimizer(self.raw_model, cfg.train.optimizer)
        self.scheduler = _build_scheduler(
            self.optimizer, cfg.train.scheduler, max_iterations=self.max_iterations
        )

        self.start_iteration = 1
        self.best_val_auc = float("-inf")
        self.best_threshold = float(cfg.test.fixed_threshold)
        self.gt_threshold = float(cfg.test.gt_threshold)

        resume_path = getattr(cfg.train, "resume_checkpoint", None)
        if resume_path:
            ckpt = load_checkpoint(
                filepath=str(resume_path),
                model=self.raw_model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                sampler=self.sampler,
                map_location=self.device,
            )
            self.start_iteration = int(ckpt.get("iteration", 0)) + 1
            self.best_val_auc = float(ckpt.get("best_val_auc", float("-inf")))
            self.best_threshold = float(ckpt.get("best_threshold", self.best_threshold))
            logger.info("Resuming training from iteration %d.", self.start_iteration)

        if self.is_distributed:
            if device.type == "cuda":
                self.model: nn.Module = DDP(
                    self.raw_model,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                )
            else:
                self.model = DDP(self.raw_model)
        else:
            self.model = self.raw_model

    def _run_validation_for_design(
        self,
        design_name: str,
        step: int,
    ) -> Tuple[Dict[str, Any], float]:
        """Evaluate ``design_name`` on validation split ``d_v`` using deterministic support."""
        d_s_len = len(self.dataset.splits[design_name].d_s)
        n_shots = min(self.num_shots, d_s_len)
        support_indices = list(range(n_shots))
        support = self.dataset.build_support_tensor(
            design_name=design_name,
            indices=support_indices,
            augment=False,
        ).to(self.device, non_blocking=True)

        val_loader = self.dataset.get_split_dataloader(
            design_name=design_name,
            split="val",
            batch_size=4,
        )

        all_true: List[np.ndarray] = []
        all_pred: List[np.ndarray] = []
        qual_samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        max_qual = int(self.cfg.aim.num_qualitative_samples)

        with torch.no_grad():
            for query_x, query_y, filenames in val_loader:
                query_x = query_x.to(self.device, non_blocking=True)
                preds = self.raw_model(query_x, support)

                preds_np = preds.detach().cpu().numpy().astype(np.float32)
                targets_np = query_y.numpy().astype(np.float32)
                all_pred.append(preds_np)
                all_true.append(targets_np)

                if self.cfg.aim.log_qualitative_maps and len(qual_samples) < max_qual:
                    qx_np = query_x.detach().cpu().numpy()
                    for idx, fname in enumerate(filenames):
                        if len(qual_samples) >= max_qual:
                            break
                        qual_samples.append(
                            (qx_np[idx, 0], targets_np[idx, 0], preds_np[idx, 0], fname)
                        )

        y_true = np.concatenate(all_true, axis=0)
        y_pred = np.concatenate(all_pred, axis=0)

        tau = select_optimal_threshold(
            y_true=y_true,
            y_pred=y_pred,
            strategy=self.cfg.test.threshold_strategy,
            fixed_threshold=float(self.cfg.test.fixed_threshold),
            gt_threshold=self.gt_threshold,
        )
        metrics = compute_drc_metrics(
            y_true=y_true,
            y_pred=y_pred,
            threshold=tau,
            gt_threshold=self.gt_threshold,
            compute_curve=bool(self.cfg.aim.log_roc_curve),
        )

        ctx = {"subset": "val", "design": design_name}
        self.aim_logger.log_scalars(
            {
                "loss_mse": metrics["loss_mse"],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "f1_score": metrics["f1_score"],
                "tpr": metrics["tpr"],
                "best_threshold": tau,
            },
            step=step,
            context=ctx,
        )
        if not math.isnan(metrics["roc_auc"]):
            self.aim_logger.log_roc_curve(
                fpr=metrics.get("roc_fpr"),
                tpr=metrics.get("roc_tpr"),
                auc_score=metrics["roc_auc"],
                step=step,
                context=ctx,
                title_label=f"{design_name} (val, {n_shots}-shot)",
            )
        self.aim_logger.log_confusion_matrix(
            cm=metrics["confusion_matrix"],
            step=step,
            context=ctx,
            title_label=f"{design_name} (val, {n_shots}-shot)",
            threshold=tau,
        )
        if qual_samples:
            self.aim_logger.log_qualitative_maps(
                samples=qual_samples,
                step=step,
                context=ctx,
                title_label=f"{design_name} (val, iter={step})",
            )

        return metrics, tau

    def validate(self, step: int) -> Tuple[float, float, Dict[str, Any]]:
        """Run validation across all training designs' ``d_v`` splits."""
        was_training = self.raw_model.training
        self.raw_model.eval()
        per_design: Dict[str, Dict[str, Any]] = {}
        try:
            for design_name in self.dataset.design_names:
                metrics, _ = self._run_validation_for_design(design_name, step=step)
                per_design[design_name] = metrics
        finally:
            if was_training:
                self.raw_model.train()

        agg = aggregate_design_metrics(per_design)
        mean_auc = agg["roc_auc"]
        mean_tau = agg["threshold"] if not math.isnan(agg["threshold"]) else float(self.cfg.test.fixed_threshold)

        val_ctx = {"subset": "val"}
        self.aim_logger.log_scalars(
            {
                "loss_mse": agg["loss_mse"],
                "accuracy": agg["accuracy"],
                "roc_auc": agg["roc_auc"],
                "f1_score": agg["f1_score"],
                "tpr": agg["tpr"],
                "best_threshold": mean_tau,
            },
            step=step,
            context=val_ctx,
        )

        logger.info(
            "[Val iter=%d] loss_mse=%.6f | acc=%.4f | roc_auc=%.4f | f1=%.4f | tpr=%.4f | tau=%.4f",
            step,
            agg["loss_mse"],
            agg["accuracy"],
            agg["roc_auc"],
            agg["f1_score"],
            agg["tpr"],
            mean_tau,
        )
        return mean_auc, mean_tau, agg

    def train(self) -> Optional[Path]:
        """Execute full meta-training loop and return path to ``best_model.pth``."""
        self.model.train()
        best_ckpt_path = self.checkpoint_dir / "best_model.pth"
        last_ckpt_path = self.checkpoint_dir / "last_model.pth"
        saved_best = False

        logger.info(
            "Starting URoute training: iters=%d..%d, tasks_per_step=%d, queries_per_task=%d, "
            "shots=%d, device=%s, world_size=%d, importance_sampling=%s.",
            self.start_iteration,
            self.max_iterations,
            self.tasks_per_step,
            self.queries_per_task,
            self.num_shots,
            self.device,
            self.world_size,
            self.sampler.enabled,
        )

        for iteration in range(self.start_iteration, self.max_iterations + 1):
            sampled_tasks = self.sampler.sample_tasks(
                num_tasks=self.tasks_per_step,
                iteration=iteration,
            )
            local_tasks = sampled_tasks[self.rank :: self.world_size]

            self.optimizer.zero_grad(set_to_none=True)
            local_records: List[Tuple[str, float, float]] = []

            for idx, (design_name, prob_t) in enumerate(local_tasks):
                episode = self.dataset.sample_episode(
                    design_name=design_name,
                    num_shots=self.num_shots,
                    num_queries=self.queries_per_task,
                    query_split="test",
                    augment=self.augment_enabled,
                    rng=self.episode_rng,
                )
                query_x = episode["query_x"].to(self.device, non_blocking=True)
                query_y = episode["query_y"].to(self.device, non_blocking=True)
                support = episode["support"].to(self.device, non_blocking=True)

                # Accumulate gradients locally; sync via DDP only on the final local task.
                # Because DDP averages gradients across world_size ranks:
                #   (1/W) * sum_r sum_{t in r} (W/T) * w_t * grad_t == (1/T) * sum_t w_t * grad_t
                sync_ctx = (
                    self.model.no_sync()
                    if (self.is_distributed and idx < len(local_tasks) - 1)
                    else nullcontext()
                )
                with sync_ctx:
                    pred = self.model(query_x, support)
                    loss_t = F.mse_loss(pred, query_y)
                    weight_t = (1.0 / max(float(prob_t), 1e-12)) if self.sampler.enabled else 1.0
                    scaled_loss = (loss_t * weight_t) * (
                        float(self.world_size) / float(self.tasks_per_step)
                    )
                    scaled_loss.backward()

                loss_scalar = float(loss_t.detach().item())
                weighted_scalar = loss_scalar * weight_t
                local_records.append((design_name, loss_scalar, weighted_scalar))

            if self.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.grad_clip_norm)

            self.optimizer.step()
            self.scheduler.step()

            # Keep Importance Sampling buffers identical across all DDP ranks
            if self.is_distributed:
                gathered_records: List[List[Tuple[str, float, float]]] = [
                    [] for _ in range(self.world_size)
                ]
                dist.all_gather_object(gathered_records, local_records)
                all_records = [rec for rank_recs in gathered_records for rec in rank_recs]
            else:
                all_records = local_records

            for design_name, loss_scalar, _ in all_records:
                self.sampler.update(design_name, loss_scalar)

            if self.is_main_process and (
                iteration % self.log_interval == 0 or iteration == self.start_iteration
            ):
                mean_mse = float(np.mean([rec[1] for rec in all_records]))
                weighted_val = float(np.mean([rec[2] for rec in all_records]))
                lr_val = float(self.optimizer.param_groups[0]["lr"])

                train_ctx = {"subset": "train"}
                self.aim_logger.log_scalars(
                    {
                        "loss_mse": mean_mse,
                        "loss_weighted": weighted_val,
                        "lr": lr_val,
                    },
                    step=iteration,
                    context=train_ctx,
                )

                prob_dict = self.sampler.get_probability_dict(iteration)
                for design_name, prob_val in prob_dict.items():
                    self.aim_logger.log_scalar(
                        "task_prob",
                        prob_val,
                        step=iteration,
                        context={"subset": "train", "design": design_name},
                    )

                logger.info(
                    "[Train iter=%d/%d] loss_mse=%.6f | loss_weighted=%.6f | lr=%.2e",
                    iteration,
                    self.max_iterations,
                    mean_mse,
                    weighted_val,
                    lr_val,
                )

            if iteration % self.eval_interval == 0 or iteration == self.max_iterations:
                if self.is_distributed:
                    dist.barrier()

                if self.is_main_process:
                    mean_auc, mean_tau, _ = self.validate(step=iteration)

                    save_checkpoint(
                        filepath=last_ckpt_path,
                        iteration=iteration,
                        model=self.raw_model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        sampler=self.sampler,
                        best_val_auc=self.best_val_auc if math.isfinite(self.best_val_auc) else 0.0,
                        best_threshold=self.best_threshold,
                        cfg=self.cfg,
                    )

                    if not math.isnan(mean_auc) and mean_auc > self.best_val_auc:
                        self.best_val_auc = mean_auc
                        self.best_threshold = mean_tau
                        save_checkpoint(
                            filepath=best_ckpt_path,
                            iteration=iteration,
                            model=self.raw_model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            sampler=self.sampler,
                            best_val_auc=self.best_val_auc,
                            best_threshold=self.best_threshold,
                            cfg=self.cfg,
                        )
                        saved_best = True
                        logger.info(
                            "New best model saved at iter=%d (val roc_auc=%.4f, tau=%.4f).",
                            iteration,
                            self.best_val_auc,
                            self.best_threshold,
                        )

                if self.is_distributed:
                    dist.barrier()

            if self.is_main_process and iteration % self.save_interval == 0:
                periodic_path = self.checkpoint_dir / f"ckpt_iter_{iteration}.pth"
                save_checkpoint(
                    filepath=periodic_path,
                    iteration=iteration,
                    model=self.raw_model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    sampler=self.sampler,
                    best_val_auc=self.best_val_auc if math.isfinite(self.best_val_auc) else 0.0,
                    best_threshold=self.best_threshold,
                    cfg=self.cfg,
                )

        if self.is_main_process:
            if saved_best and best_ckpt_path.is_file():
                return best_ckpt_path
            if last_ckpt_path.is_file():
                return last_ckpt_path
        return None
