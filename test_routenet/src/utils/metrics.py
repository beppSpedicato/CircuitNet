"""Streaming and batch DRC evaluation metrics matching uroute/src/utils/metrics.py."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def binarize_ground_truth(y_true: np.ndarray, gt_threshold: float = 0.1) -> np.ndarray:
    """Convert DRC violation maps to binary hotspot labels.

    Uses ``>= gt_threshold`` when ``gt_threshold > 0`` (matching CircuitNet),
    and ``> 0.0`` when ``gt_threshold <= 0`` so zero-valued pixels remain negative.
    """
    arr = np.asarray(y_true, dtype=np.float64)
    if gt_threshold > 0.0:
        return (arr >= float(gt_threshold)).astype(np.uint8)
    return (arr > 0.0).astype(np.uint8)


def _to_sample_pixel_matrix(arr: np.ndarray) -> np.ndarray:
    """Reshape ``(N, 1, H, W)``, ``(N, H, W)``, or ``(H, W)`` arrays to ``(N, H*W)``."""
    data = np.asarray(arr, dtype=np.float64)
    if data.ndim == 2:
        return data.reshape(1, -1)
    if data.ndim >= 3:
        return data.reshape(data.shape[0], -1)
    return data.reshape(1, -1)


class MultiThresholdDRCMetricAccumulator:
    """Streaming accumulator for URoute/CircuitNet multi-threshold DRC metrics.

    Processes predictions batch-by-batch in constant memory while producing the
    exact same outputs as ``uroute/src/utils/metrics.py::compute_drc_metrics_multithreshold``:
    - Continuous ``loss_mse`` over all pixels.
    - Ground truth binarized with fixed ``gt_threshold`` (``>=`` if ``> 0`` else ``> 0``).
    - Prediction sweep over ``np.linspace(0, 1, endpoint=False, num=num_pred_thresholds)``.
    - Degenerate per-sample rows (``no_negatives | no_positives | no_pred_positives``) excluded.
    - Micro-pooled confusion matrix ``TN, FP, FN, TP`` for ``accuracy``, ``f1_score``,
      ``tpr``, ``fpr``, and ``precision``.
    - Macro ``roc_fpr`` / ``roc_tpr`` averaged across valid samples per threshold and
      integrated via the trapezoidal rule matching ``drc_prediction/utils/metrics.py``.
    """

    def __init__(
        self,
        gt_threshold: float = 0.1,
        num_pred_thresholds: int = 200,
    ) -> None:
        num_thr = int(num_pred_thresholds)
        if num_thr <= 0:
            raise ValueError(
                f"num_pred_thresholds must be positive, got {num_pred_thresholds}."
            )

        self.gt_threshold = float(gt_threshold)
        self.num_pred_thresholds = num_thr
        self.thresholds = np.linspace(0.0, 1.0, endpoint=False, num=num_thr)

        self.mse_sq_err_sum = 0.0
        self.mse_pixel_count = 0
        self.num_samples = 0
        self.num_valid_gt_samples = 0

        self.total_tn = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_tp = 0

        self.tpr_sum = np.zeros(num_thr, dtype=np.float64)
        self.fpr_sum = np.zeros(num_thr, dtype=np.float64)
        self.valid_count = np.zeros(num_thr, dtype=np.int64)

    def update(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Accumulate metrics for a batch of target and predicted DRC maps."""
        y_true_2d = _to_sample_pixel_matrix(y_true)
        y_pred_2d = _to_sample_pixel_matrix(y_pred)
        if y_true_2d.shape != y_pred_2d.shape:
            raise ValueError(
                f"Shape mismatch between y_true {y_true_2d.shape} and y_pred {y_pred_2d.shape}."
            )

        if y_true_2d.size > 0:
            diff = y_pred_2d - y_true_2d
            self.mse_sq_err_sum += float(np.sum(diff * diff))
            self.mse_pixel_count += int(y_true_2d.size)

        batch_size, num_pixels = y_true_2d.shape
        self.num_samples += batch_size

        gt_bin_2d = binarize_ground_truth(y_true_2d, gt_threshold=self.gt_threshold)
        num_thr = self.num_pred_thresholds
        thresholds = self.thresholds

        for i in range(batch_size):
            pos_mask = gt_bin_2d[i].astype(bool)
            pos_i = int(pos_mask.sum())
            neg_i = num_pixels - pos_i
            # Equivalent to filtering out no_positives and no_negatives
            if pos_i == 0 or neg_i == 0:
                continue

            self.num_valid_gt_samples += 1

            preds_i = y_pred_2d[i]
            bins = np.searchsorted(thresholds, preds_i, side="right")
            pos_counts = np.bincount(bins[pos_mask], minlength=num_thr + 1)
            neg_counts = np.bincount(bins[~pos_mask], minlength=num_thr + 1)

            tp_k = np.cumsum(pos_counts[1:][::-1])[::-1]
            fp_k = np.cumsum(neg_counts[1:][::-1])[::-1]
            fn_k = pos_i - tp_k
            tn_k = neg_i - fp_k

            # Equivalent to filtering out no_pred_positives = (tp == 0) & (fp == 0)
            valid_k = (tp_k + fp_k) > 0
            if not np.any(valid_k):
                continue

            self.total_tp += int(tp_k[valid_k].sum())
            self.total_fp += int(fp_k[valid_k].sum())
            self.total_fn += int(fn_k[valid_k].sum())
            self.total_tn += int(tn_k[valid_k].sum())

            self.tpr_sum[valid_k] += tp_k[valid_k] / float(pos_i)
            self.fpr_sum[valid_k] += fp_k[valid_k] / float(neg_i)
            self.valid_count[valid_k] += 1

    def compute(self, compute_curve: bool = True) -> Dict[str, Any]:
        """Finalize and return all aggregated DRC metrics."""
        loss_mse = (
            float(self.mse_sq_err_sum / self.mse_pixel_count)
            if self.mse_pixel_count > 0
            else float("nan")
        )

        total_tn = self.total_tn
        total_fp = self.total_fp
        total_fn = self.total_fn
        total_tp = self.total_tp

        total = total_tp + total_tn + total_fp + total_fn
        acc = float((total_tp + total_tn) / total) if total > 0 else float("nan")
        f1_denom = (2 * total_tp) + total_fp + total_fn
        f1_val = float((2 * total_tp) / f1_denom) if f1_denom > 0 else 0.0
        tpr_val = (
            float(total_tp / (total_tp + total_fn))
            if (total_tp + total_fn) > 0
            else float("nan")
        )
        fpr_val = (
            float(total_fp / (total_fp + total_tn))
            if (total_fp + total_tn) > 0
            else float("nan")
        )
        precision_val = (
            float(total_tp / (total_tp + total_fp))
            if (total_tp + total_fp) > 0
            else float("nan")
        )

        cm = np.array([[total_tn, total_fp], [total_fn, total_tp]], dtype=np.int64)

        roc_auc = float("nan")
        roc_fpr_arr: Optional[np.ndarray] = None
        roc_tpr_arr: Optional[np.ndarray] = None

        has_valid = self.valid_count > 0
        if np.any(has_valid):
            macro_fpr = self.fpr_sum[has_valid] / self.valid_count[has_valid]
            macro_tpr = self.tpr_sum[has_valid] / self.valid_count[has_valid]

            # Match drc_prediction/utils/metrics.py get_sorted_list:
            # keep first occurrence of each FPR value, reverse, sort ascending by (fpr, tpr)
            dedup_fpr: List[float] = []
            dedup_tpr: List[float] = []
            seen_fpr = set()
            for f_val, t_val in zip(macro_fpr.tolist(), macro_tpr.tolist()):
                if f_val not in seen_fpr:
                    seen_fpr.add(f_val)
                    dedup_fpr.append(f_val)
                    dedup_tpr.append(t_val)
            dedup_fpr.reverse()
            dedup_tpr.reverse()

            pairs = sorted(zip(dedup_fpr, dedup_tpr))
            fpr_list = [p[0] for p in pairs] + [1.0]
            tpr_list = [p[1] for p in pairs] + [1.0]

            roc_auc = 0.0
            for j in range(len(tpr_list) - 1):
                roc_auc += (
                    (tpr_list[j] + tpr_list[j + 1])
                    * (fpr_list[j + 1] - fpr_list[j])
                    / 2.0
                )
            roc_auc = float(roc_auc)

            if compute_curve:
                roc_fpr_arr = np.asarray(fpr_list, dtype=np.float64)
                roc_tpr_arr = np.asarray(tpr_list, dtype=np.float64)

        result: Dict[str, Any] = {
            "loss_mse": loss_mse,
            "accuracy": acc,
            "roc_auc": roc_auc,
            "f1_score": f1_val,
            "tpr": tpr_val,
            "fpr": fpr_val,
            "precision": precision_val,
            "threshold": float("nan"),
            "num_pred_thresholds": self.num_pred_thresholds,
            "num_samples": self.num_samples,
            "num_valid_gt_samples": self.num_valid_gt_samples,
            "cm_tn": total_tn,
            "cm_fp": total_fp,
            "cm_fn": total_fn,
            "cm_tp": total_tp,
            "confusion_matrix": cm,
        }
        if compute_curve:
            result["roc_fpr"] = roc_fpr_arr
            result["roc_tpr"] = roc_tpr_arr
        return result


def compute_drc_metrics_multithreshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    gt_threshold: float = 0.1,
    num_pred_thresholds: int = 200,
    compute_curve: bool = True,
) -> Dict[str, Any]:
    """Compute DRC test metrics over in-memory arrays via ``MultiThresholdDRCMetricAccumulator``."""
    acc = MultiThresholdDRCMetricAccumulator(
        gt_threshold=gt_threshold,
        num_pred_thresholds=num_pred_thresholds,
    )
    acc.update(y_true=y_true, y_pred=y_pred)
    return acc.compute(compute_curve=compute_curve)
