"""Meta-testing engine: standard N-shot, shot-scaling (1..7), and 4-subset robustness."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from src.datasets import CircuitNetDRCMetaDataset
from src.utils import (
    AimLogger,
    aggregate_design_metrics,
    compute_drc_metrics_multithreshold,
)

logger = logging.getLogger(__name__)


class Evaluator:
    """Runs all test-time evaluation protocols defined in the URoute implementation plan."""

    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        dataset: CircuitNetDRCMetaDataset,
        aim_logger: AimLogger,
        device: torch.device,
        ckpt_best_threshold: Optional[float] = None,
    ) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.model.eval()
        self.dataset = dataset
        self.aim_logger = aim_logger
        self.device = device
        self.ckpt_best_threshold = (
            float(ckpt_best_threshold) if ckpt_best_threshold is not None else None
        )

        self.default_shots = int(cfg.test.default_shots)
        self.shot_scaling_list = [int(s) for s in cfg.test.shot_scaling_list]
        self.robustness_subsets = int(cfg.test.robustness_subsets)
        self.threshold_strategy = cfg.test.threshold_strategy
        self.fixed_threshold = float(cfg.test.fixed_threshold)
        self.gt_threshold = float(cfg.test.gt_threshold)
        self.num_pred_thresholds = int(cfg.test.num_pred_thresholds)

    def _predict_split(
        self,
        design_name: str,
        split_name: str,
        support_indices: Sequence[int],
        collect_qualitative: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]]:
        support = self.dataset.build_support_tensor(
            design_name=design_name,
            indices=support_indices,
            augment=False,
        ).to(self.device, non_blocking=True)

        loader = self.dataset.get_split_dataloader(
            design_name=design_name,
            split=split_name,
            batch_size=4,
        )

        all_true: List[np.ndarray] = []
        all_pred: List[np.ndarray] = []
        qual_samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        max_qual = int(self.cfg.aim.num_qualitative_samples)

        with torch.no_grad():
            for query_x, query_y, filenames in loader:
                query_x = query_x.to(self.device, non_blocking=True)
                preds = self.model(query_x, support)

                preds_np = preds.detach().cpu().numpy().astype(np.float32)
                targets_np = query_y.numpy().astype(np.float32)
                all_pred.append(preds_np)
                all_true.append(targets_np)

                if collect_qualitative and self.cfg.aim.log_qualitative_maps and len(qual_samples) < max_qual:
                    qx_np = query_x.detach().cpu().numpy()
                    for idx, fname in enumerate(filenames):
                        if len(qual_samples) >= max_qual:
                            break
                        qual_samples.append(
                            (qx_np[idx, 0], targets_np[idx, 0], preds_np[idx, 0], fname)
                        )

        return np.concatenate(all_true, axis=0), np.concatenate(all_pred, axis=0), qual_samples

    def _evaluate_design(
        self,
        design_name: str,
        support_indices: Sequence[int],
        step: int,
        log_artifacts: bool = True,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        effective_shots = len(support_indices)
        y_true, y_pred, qual_samples = self._predict_split(
            design_name=design_name,
            split_name="test",
            support_indices=support_indices,
            collect_qualitative=log_artifacts,
        )

        metrics = compute_drc_metrics_multithreshold(
            y_true=y_true,
            y_pred=y_pred,
            gt_threshold=self.gt_threshold,
            num_pred_thresholds=self.num_pred_thresholds,
            compute_curve=bool(log_artifacts and self.cfg.aim.log_roc_curve),
        )

        ctx: Dict[str, Any] = {
            "subset": "test",
            "design": design_name,
            "shots": effective_shots,
        }
        if extra_context:
            ctx.update(extra_context)

        self.aim_logger.log_scalars(
            {
                "loss_mse": metrics["loss_mse"],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "f1_score": metrics["f1_score"],
                "tpr": metrics["tpr"],
            },
            step=step,
            context=ctx,
        )

        if log_artifacts:
            label = f"{design_name} ({effective_shots}-shot)"
            if not math.isnan(metrics["roc_auc"]):
                self.aim_logger.log_roc_curve(
                    fpr=metrics.get("roc_fpr"),
                    tpr=metrics.get("roc_tpr"),
                    auc_score=metrics["roc_auc"],
                    step=step,
                    context=ctx,
                    title_label=label,
                )
            self.aim_logger.log_confusion_matrix(
                cm=metrics["confusion_matrix"],
                step=step,
                context=ctx,
                title_label=label,
                threshold=None,
            )
            if qual_samples:
                self.aim_logger.log_qualitative_maps(
                    samples=qual_samples,
                    step=step,
                    context=ctx,
                    title_label=label,
                )

        return metrics

    def evaluate_standard(self) -> Dict[str, Any]:
        """Standard N-shot evaluation (default N=5) on all test designs' ``d_t`` splits."""
        logger.info("=== Standard %d-shot evaluation ===", self.default_shots)
        per_design: Dict[str, Dict[str, Any]] = {}

        for design_name in self.dataset.design_names:
            d_s_len = len(self.dataset.splits[design_name].d_s)
            effective_n = min(self.default_shots, d_s_len)
            if effective_n < self.default_shots:
                logger.warning(
                    "Design '%s' has |d_s|=%d < default_shots=%d; evaluating with %d shot(s).",
                    design_name,
                    d_s_len,
                    self.default_shots,
                    effective_n,
                )
            support_indices = list(range(effective_n))
            metrics = self._evaluate_design(
                design_name=design_name,
                support_indices=support_indices,
                step=effective_n,
                log_artifacts=True,
            )
            per_design[design_name] = metrics
            logger.info(
                "[Test %s | %d-shot] acc=%.4f | roc_auc=%.4f | f1=%.4f | tpr=%.4f | mse=%.6f | gt_thr=%.3f | n_thr=%d",
                design_name,
                effective_n,
                metrics["accuracy"],
                metrics["roc_auc"],
                metrics["f1_score"],
                metrics["tpr"],
                metrics["loss_mse"],
                self.gt_threshold,
                self.num_pred_thresholds,
            )

        agg = aggregate_design_metrics(per_design)
        self.aim_logger.log_scalars(
            {
                "loss_mse": agg["loss_mse"],
                "accuracy": agg["accuracy"],
                "roc_auc": agg["roc_auc"],
                "f1_score": agg["f1_score"],
                "tpr": agg["tpr"],
            },
            step=self.default_shots,
            context={"subset": "test", "shots": self.default_shots},
        )
        logger.info(
            "[Test MEAN | %d-shot] acc=%.4f | roc_auc=%.4f | f1=%.4f | tpr=%.4f | mse=%.6f",
            self.default_shots,
            agg["accuracy"],
            agg["roc_auc"],
            agg["f1_score"],
            agg["tpr"],
            agg["loss_mse"],
        )
        return {"per_design": per_design, "mean": agg}

    def evaluate_shot_scaling(self) -> Dict[int, Dict[str, Any]]:
        """Evaluate performance across ``cfg.test.shot_scaling_list`` (e.g., 1..7 shots)."""
        logger.info("=== Shot-scaling evaluation: %s ===", self.shot_scaling_list)
        results: Dict[int, Dict[str, Any]] = {}

        for n_shots in self.shot_scaling_list:
            per_design: Dict[str, Dict[str, Any]] = {}
            for design_name in self.dataset.design_names:
                d_s_len = len(self.dataset.splits[design_name].d_s)
                effective_n = min(n_shots, d_s_len)
                if effective_n < n_shots:
                    logger.warning(
                        "Shot-scaling N=%d capped to |d_s|=%d for design '%s'.",
                        n_shots,
                        d_s_len,
                        design_name,
                    )
                # Nested prefixes ensure smooth comparison across shot counts
                support_indices = list(range(effective_n))
                metrics = self._evaluate_design(
                    design_name=design_name,
                    support_indices=support_indices,
                    step=n_shots,
                    log_artifacts=False,
                    extra_context={"protocol": "shot_scaling", "requested_shots": n_shots},
                )
                per_design[design_name] = metrics

            agg = aggregate_design_metrics(per_design)
            self.aim_logger.log_scalars(
                {
                    "loss_mse": agg["loss_mse"],
                    "accuracy": agg["accuracy"],
                    "roc_auc": agg["roc_auc"],
                    "f1_score": agg["f1_score"],
                    "tpr": agg["tpr"],
                },
                step=n_shots,
                context={"subset": "test", "protocol": "shot_scaling"},
            )
            logger.info(
                "[Shot-Scaling N=%d MEAN] acc=%.4f | roc_auc=%.4f | f1=%.4f | tpr=%.4f",
                n_shots,
                agg["accuracy"],
                agg["roc_auc"],
                agg["f1_score"],
                agg["tpr"],
            )
            results[n_shots] = {"per_design": per_design, "mean": agg}

        return results

    def evaluate_robustness(self) -> Dict[str, Dict[str, float]]:
        """Partition ``d_s`` into disjoint subsets and report mean/std across subsets."""
        n_subsets = max(1, self.robustness_subsets)
        logger.info("=== Robustness evaluation (%d disjoint subsets) ===", n_subsets)
        summary: Dict[str, Dict[str, float]] = {}

        for design_name in self.dataset.design_names:
            d_s_len = len(self.dataset.splits[design_name].d_s)
            all_indices = np.arange(d_s_len)
            partitions = [p.tolist() for p in np.array_split(all_indices, n_subsets) if len(p) > 0]

            if len(partitions) < n_subsets:
                logger.warning(
                    "Design '%s' has |d_s|=%d < %d subsets; evaluating %d non-empty subset(s).",
                    design_name,
                    d_s_len,
                    n_subsets,
                    len(partitions),
                )

            acc_list: List[float] = []
            auc_list: List[float] = []
            f1_list: List[float] = []
            tpr_list: List[float] = []

            for subset_idx, part_indices in enumerate(partitions):
                use_indices = part_indices[: self.default_shots]
                if len(use_indices) < self.default_shots:
                    logger.warning(
                        "Robustness design '%s' subset %d has %d sample(s) (< default_shots=%d).",
                        design_name,
                        subset_idx,
                        len(use_indices),
                        self.default_shots,
                    )

                metrics = self._evaluate_design(
                    design_name=design_name,
                    support_indices=use_indices,
                    step=subset_idx,
                    log_artifacts=False,
                    extra_context={"protocol": "robustness", "support_subset": subset_idx},
                )
                acc_list.append(float(metrics["accuracy"]))
                auc_list.append(float(metrics["roc_auc"]))
                f1_list.append(float(metrics["f1_score"]))
                tpr_list.append(float(metrics["tpr"]))

            def _nan_stats(vals: List[float]) -> Tuple[float, float]:
                arr = np.asarray(vals, dtype=np.float64)
                valid = arr[~np.isnan(arr)]
                if valid.size == 0:
                    return float("nan"), float("nan")
                return float(np.mean(valid)), float(np.std(valid))

            acc_mean, acc_std = _nan_stats(acc_list)
            auc_mean, auc_std = _nan_stats(auc_list)
            f1_mean, f1_std = _nan_stats(f1_list)
            tpr_mean, tpr_std = _nan_stats(tpr_list)

            design_stats = {
                "accuracy_mean": acc_mean,
                "accuracy_std": acc_std,
                "roc_auc_mean": auc_mean,
                "roc_auc_std": auc_std,
                "f1_score_mean": f1_mean,
                "f1_score_std": f1_std,
                "tpr_mean": tpr_mean,
                "tpr_std": tpr_std,
            }
            summary[design_name] = design_stats

            self.aim_logger.log_scalars(
                design_stats,
                step=n_subsets,
                context={"subset": "test", "design": design_name, "protocol": "robustness_summary"},
            )
            logger.info(
                "[Robustness %s | %d subsets] acc=%.4f+/-%.4f | roc_auc=%.4f+/-%.4f | f1=%.4f+/-%.4f",
                design_name,
                len(partitions),
                acc_mean,
                acc_std,
                auc_mean,
                auc_std,
                f1_mean,
                f1_std,
            )

        return summary

    def run_all(self) -> Dict[str, Any]:
        """Run standard N-shot, shot-scaling, and robustness evaluation protocols."""
        return {
            "standard": self.evaluate_standard(),
            "shot_scaling": self.evaluate_shot_scaling(),
            "robustness": self.evaluate_robustness(),
        }
