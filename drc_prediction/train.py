# Copyright 2022 CircuitNet. All rights reserved.

import os
import torch
import torch.optim as optim
from tqdm import tqdm

from datasets.build_dataset import (
    build_dataset,
    build_uroute_train_loader,
    build_uroute_val_loader,
)
from utils.losses import build_loss, compute_per_sample_loss
from utils.metrics import build_metric, compute_uroute_drc_metrics
from models.build_model import build_model
from math import cos, pi
import os
from aim import Run
import hydra
import numpy as np
import omegaconf
from utils.seed import set_random_seed

def features_to_device(feature, label, CFG):
    if CFG.get('cpu', False):
        return feature, label
    else:
        gpu_id = CFG.get('gpu_id', CFG['gpu'])  # default GPU 0
        device = torch.device(f'cuda:{gpu_id}')
        return feature.to(device), label.to(device)

def uroute_batch_to_device(query_x, query_y, support_x, support_y, CFG):
    if CFG.get('cpu', False):
        return query_x, query_y, support_x, support_y
    gpu_id = CFG.get('gpu_id', CFG['gpu'])
    device = torch.device(f'cuda:{gpu_id}')
    return (
        query_x.to(device),
        query_y.to(device),
        support_x.to(device),
        support_y.to(device),
    )

def checkpoint(model, epoch, save_path, run: Run):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    model_out_path = os.path.join(save_path, f"model_iters_{epoch}.pth")
    torch.save({'state_dict': model.state_dict()}, model_out_path)
    run.log_info("Checkpoint saved to {}".format(model_out_path))
        
class CosineRestartLr(object):
    def __init__(self,
                 base_lr,
                 periods,
                 restart_weights = [1],
                 min_lr = None,
                 min_lr_ratio = None):
        self.periods = periods
        self.min_lr = min_lr
        self.min_lr_ratio = min_lr_ratio
        self.restart_weights = restart_weights
        super().__init__()

        self.cumulative_periods = [
            sum(self.periods[0:i + 1]) for i in range(0, len(self.periods))
        ]

        self.base_lr = base_lr

    def annealing_cos(self, start: float,
                    end: float,
                    factor: float,
                    weight: float = 1.) -> float:
        cos_out = cos(pi * factor) + 1
        return end + 0.5 * weight * (start - end) * cos_out

    def get_position_from_periods(self, iteration: int, cumulative_periods):
        for i, period in enumerate(cumulative_periods):
            if iteration < period:
                return i
        raise ValueError(f'Current iteration {iteration} exceeds '
                        f'cumulative_periods {cumulative_periods}')


    def get_lr(self, iter_num, base_lr: float):
        target_lr = self.min_lr  # type:ignore

        idx = self.get_position_from_periods(iter_num, self.cumulative_periods)
        current_weight = self.restart_weights[idx]
        nearest_restart = 0 if idx == 0 else self.cumulative_periods[idx - 1]
        current_periods = self.periods[idx]

        alpha = min((iter_num - nearest_restart) / current_periods, 1)
        return self.annealing_cos(base_lr, target_lr, alpha, current_weight)

    
    def _set_lr(self, optimizer, lr_groups):
        if isinstance(optimizer, dict):
            for k, optim in optimizer.items():
                for param_group, lr in zip(optim.param_groups, lr_groups[k]):
                    param_group['lr'] = lr
        else:
            for param_group, lr in zip(optimizer.param_groups,
                                        lr_groups):
                param_group['lr'] = lr

    def get_regular_lr(self, iter_num):
        return [self.get_lr(iter_num, _base_lr) for _base_lr in self.base_lr]  # iters

    def set_init_lr(self, optimizer):
        for group in optimizer.param_groups:  # type: ignore
            group.setdefault('initial_lr', group['lr'])
            self.base_lr = [group['initial_lr'] for group in optimizer.param_groups  # type: ignore
        ]


def validate(model, loss_fn, metrics, val_loader, CFG):
    model.eval()

    avg_metrics = {k: 0.0 for k in metrics.keys()}
    avg_loss = 0.0
    n = 0

    with torch.no_grad():
        for feature, label, _ in val_loader:
            input, target = features_to_device(feature, label, CFG)

            prediction = model(input)
            avg_loss += loss_fn(prediction, target).item()

            pred_cpu = prediction.squeeze(1).detach().cpu()
            tgt_cpu = target.cpu()
            for name, fn in metrics.items():
                v = fn(tgt_cpu, pred_cpu)
                if v != 1:
                    avg_metrics[name] += float(v)

            n += 1

    if n > 0:
        avg_loss /= n
        for k in avg_metrics:
            avg_metrics[k] /= n

    model.train()
    return avg_loss, avg_metrics


def validate_uroute(model, loss_fn, metrics, val_loader, CFG):
    model.eval()
    avg_loss = 0.0
    n = 0
    label_threshold = float(CFG.get('threshold', 0.1))
    extra_metric_names = [
        k for k in metrics.keys()
        if k.upper() not in ('AUC', 'AUC_POOLED', 'ACC', 'TPR', 'F1', 'NRMS', 'SSIM')
    ]
    extra_sums = {k: 0.0 for k in extra_metric_names}
    extra_counts = {k: 0 for k in extra_metric_names}

    def _iter_val_preds():
        nonlocal avg_loss, n
        with torch.no_grad():
            for query_x, query_y, support_x, support_y, task_key, _ in val_loader:
                query_x, query_y, support_x, support_y = uroute_batch_to_device(
                    query_x, query_y, support_x, support_y, CFG
                )
                prediction = model(query_x, support_x, support_y)
                avg_loss += loss_fn(prediction, query_y).item()
                n += 1
                tgt_cpu = query_y.detach().cpu()
                pred_cpu = prediction.detach().cpu()
                for k in extra_metric_names:
                    v = float(metrics[k](tgt_cpu, pred_cpu.squeeze(1)))
                    if not np.isnan(v):
                        extra_sums[k] += v
                        extra_counts[k] += 1
                tk = task_key[0] if isinstance(task_key, (list, tuple)) else str(task_key)
                yield tgt_cpu, pred_cpu, tk

    drc_res = compute_uroute_drc_metrics(
        _iter_val_preds(),
        pred_threshold=float(CFG.get('pred_threshold', 0.5)),
        label_threshold=label_threshold,
    )

    if n > 0:
        avg_loss /= n

    avg_metrics = {}
    for k in metrics.keys():
        ku = k.upper()
        if ku in drc_res:
            avg_metrics[k] = drc_res[ku]
        else:
            avg_metrics[k] = (
                extra_sums[k] / extra_counts[k] if extra_counts[k] > 0 else float('nan')
            )
    if 'AUC' not in {k.upper() for k in avg_metrics.keys()}:
        avg_metrics['AUC'] = drc_res['AUC']

    model.train()
    return avg_loss, avg_metrics


@hydra.main(version_base=None, config_path="./config", config_name="drc_train_correct")
def train(CFG: omegaconf.dictconfig.DictConfig):
    run = Run(experiment="drc_centralized_train_corrected")
    run['hparams'] = CFG

    if CFG.get('seed') is not None:
        set_random_seed(CFG.seed)

    if not os.path.exists(CFG.save_path):
        os.makedirs(CFG.save_path)

    CFG = dict(CFG)
    is_uroute = (CFG.get('model_type') == 'URouteNet')

    print('===> Loading datasets')
    importance_sampler = None
    if is_uroute:
        run.add_tag('URouteNet')
        train_loader, importance_sampler, train_dataset = build_uroute_train_loader(CFG)
        train_iter = iter(train_loader)
        if CFG.get('ann_file_val', None) is not None:
            val_loader = build_uroute_val_loader(CFG, train_dataset=train_dataset)
        else:
            val_loader = None
    else:
        # Train loader (iterable infinite stream)
        train_opt = dict(CFG)
        train_opt['ann_file'] = CFG['ann_file_train']
        train_opt['test_mode'] = False
        train_loader = build_dataset(train_opt)

        # Val loader (finite, deterministic)
        val_opt = dict(CFG)
        if CFG.get('ann_file_val', None) is not None:
            val_opt['ann_file'] = CFG['ann_file_val']
            val_opt['test_mode'] = True
            val_loader = build_dataset(val_opt)
        else:
            val_loader = None
            val_opt['test_mode'] = False

    print('===> Building model')
    # Initialize model parameters (pass copy because build_model pops keys)
    model_opt = dict(CFG)
    model_opt['test_mode'] = False
    model = build_model(model_opt)

    # Set Device
    if not CFG.get('cpu', False):
        gpu_id = CFG.get('gpu', 0)
        print(f"===> Using GPU: {gpu_id}")
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
        model = model.to(device)
    
    # Build loss (pass copy because build_loss pops loss_type)
    loss = build_loss(dict(CFG))

    # Build validation metrics
    metrics = {k: build_metric(k) for k in CFG['eval_metric']}

    # Build Optimzer
    optimizer = optim.AdamW(model.parameters(), lr=CFG['lr'],  betas=(0.9, 0.999), weight_decay=CFG['weight_decay'])

    # Build lr scheduler
    cosine_lr = CosineRestartLr(CFG['lr'], [CFG['max_iters']], [1], 1e-7)
    cosine_lr.set_init_lr(optimizer)

    epoch_loss = 0
    iter_num = 0
    print_freq = int(CFG.get('print_freq', 100))
    save_freq = CFG['save_freq']
    epoch = 0
    use_is = bool(CFG.get('use_importance_sampling', True))

    while iter_num < CFG['max_iters']:
        steps_this_epoch = min(print_freq, CFG['max_iters'] - iter_num)
        with tqdm(total=steps_this_epoch) as bar:
            if is_uroute:
                for _ in range(steps_this_epoch):
                    query_x, query_y, support_x, support_y, task_idx, p_sampled, _ = next(train_iter)
                    query_x, query_y, support_x, support_y = uroute_batch_to_device(
                        query_x, query_y, support_x, support_y, CFG
                    )

                    regular_lr = cosine_lr.get_regular_lr(iter_num)
                    cosine_lr._set_lr(optimizer, regular_lr)

                    prediction = model(query_x, support_x, support_y)
                    per_ep_loss = compute_per_sample_loss(loss, prediction, query_y)
                    raw_loss = per_ep_loss.mean()

                    if use_is and importance_sampler.n_tasks > 1:
                        weights = 1.0 / (
                            importance_sampler.n_tasks
                            * p_sampled.to(per_ep_loss.device).clamp(min=1e-12)
                        )
                        meta_loss = (per_ep_loss * weights).mean()
                    else:
                        meta_loss = raw_loss

                    optimizer.zero_grad()
                    meta_loss.backward()
                    optimizer.step()

                    for t_i, l_i in zip(
                        task_idx.tolist(), per_ep_loss.detach().cpu().tolist()
                    ):
                        importance_sampler.update(int(t_i), float(l_i))

                    run.track(
                        value=raw_loss.item(),
                        name="Pixel Loss",
                        context={'subset': 'global'},
                        step=iter_num,
                    )
                    run.track(
                        value=meta_loss.item(),
                        name="Weighted Meta Loss",
                        context={'subset': 'global'},
                        step=iter_num,
                    )

                    epoch_loss += raw_loss.item()
                    iter_num += 1
                    bar.update(1)
            else:
                for feature, label, _ in train_loader:
                    input, target = features_to_device(feature, label, CFG)

                    regular_lr = cosine_lr.get_regular_lr(iter_num)
                    cosine_lr._set_lr(optimizer, regular_lr)

                    prediction = model(input)

                    optimizer.zero_grad()
                    pixel_loss = loss(prediction, target)

                    run.track(
                        value=pixel_loss.item(),
                        name="Pixel Loss",
                        context={'subset': 'global'},
                        step=iter_num,
                    )

                    epoch_loss += pixel_loss.item()
                    
                    pixel_loss.backward()
                    optimizer.step()

                    iter_num += 1
                    
                    bar.update(1)

                    if iter_num % print_freq == 0 or iter_num >= CFG['max_iters']:
                        break

        avg_epoch_loss = epoch_loss / max(steps_this_epoch, 1)
        print("===> Iters[{}]({}/{}): Loss: {:.4f}".format(iter_num, iter_num, CFG['max_iters'], avg_epoch_loss))
        run.track(
            value=avg_epoch_loss,
            name="Epoch Loss",
            context={'subset': 'global'},
            step=epoch,
        )

        if is_uroute and importance_sampler is not None:
            for t_name, t_prob in importance_sampler.get_probs_dict().items():
                run.track(
                    value=t_prob,
                    name=f"Task Prob/{t_name}",
                    context={'subset': 'sampling'},
                    step=epoch,
                )
        
        if iter_num % save_freq == 0:
            checkpoint(model, iter_num, CFG['save_path'], run)

        if epoch % CFG.get('eval_freq_epochs', 1) == 0 and val_loader is not None:
            if is_uroute:
                val_loss, val_metrics = validate_uroute(model, loss, metrics, val_loader, CFG)
            else:
                val_loss, val_metrics = validate(model, loss, metrics, val_loader, CFG)
            run.track(
                value=val_loss,
                name="Val Pixel Loss",
                context={'subset': 'val'},
                step=epoch,
            )
            for k, v in val_metrics.items():
                if not np.isnan(v):
                    run.track(
                        value=v,
                        name=f"Val {k}",
                        context={'subset': 'val'},
                        step=epoch,
                    )
            print(
                "===> Val[epoch {}]: loss {:.4f} ".format(
                    epoch, val_loss
                ) + " ".join([f"{k}:{val_metrics[k]:.4f}" for k in val_metrics])
            )

        epoch += 1
        epoch_loss = 0

if __name__ == "__main__":
    train()
