"""DRC evaluation metrics, threshold selection, and aggregation helpers."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def binarize_ground_truth(y_true: np.ndarray, gt_threshold: float = 0.1) -> np.ndarray:
    """Convert normalized DRC violation maps to binary hotspot labels.

    Uses ``>= gt_threshold`` when ``gt_threshold > 0`` (matching CircuitNet),
    and ``> 0.0`` when ``gt_threshold <= 0`` so zero-valued pixels remain negative.
    """
    arr = np.asarray(y_true, dtype=np.float64)
    if gt_threshold > 0.0:
        return (arr >= float(gt_threshold)).astype(np.uint8)
    return (arr > 0.0).astype(np.uint8)


def _downsample_curve(
    x: np.ndarray, y: np.ndarray, max_points: int = 2000
) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly subsample a curve while preserving both endpoints."""
    if max_points <= 0 or len(x) <= max_points:
        return x, y
    indices = np.linspace(0, len(x) - 1, num=max_points, dtype=int)
    indices[0] = 0
    indices[-1] = len(x) - 1
    return x[indices], y[indices]


def select_optimal_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    strategy: Union[str, float, int] = "youden_val",
    fixed_threshold: float = 0.5,
    gt_threshold: float = 0.1,
) -> float:
    """Select binarization threshold tau using validation predictions or a fixed value.

    Supported strategies:
    - ``float`` / ``int``: returns that threshold directly.
    - ``"fixed"``: returns ``fixed_threshold``.
    - ``"youden_val"``: maximizes Youden's J statistic (TPR - FPR) on the ROC curve.
    - ``"best_f1_val"``: maximizes F1-score along the precision-recall curve.
    """
    if isinstance(strategy, (int, float)) and not isinstance(strategy, bool):
        return float(strategy)

    strategy_str = str(strategy).strip().lower()
    if strategy_str == "fixed":
        return float(fixed_threshold)

    # Allow numeric string overrides passed via Hydra CLI (e.g., threshold_strategy=0.35)
    try:
        return float(strategy_str)
    except ValueError:
        pass

    y_true_bin = binarize_ground_truth(y_true, gt_threshold=gt_threshold).ravel()
    y_score = np.asarray(y_pred, dtype=np.float64).ravel()

    if y_true_bin.size == 0 or np.unique(y_true_bin).size < 2:
        logger.warning(
            "Single-class ground truth encountered during threshold selection (%s); "
            "falling back to fixed_threshold=%.4f.",
            strategy_str,
            fixed_threshold,
        )
        return float(fixed_threshold)

    if strategy_str == "youden_val":
        fpr, tpr, thresholds = roc_curve(y_true_bin, y_score)
        finite_mask = np.isfinite(thresholds)
        if not np.any(finite_mask):
            return float(fixed_threshold)
        in_range_mask = finite_mask & (thresholds >= 0.0) & (thresholds <= 1.0)
        mask = in_range_mask if np.any(in_range_mask) else finite_mask
        j_scores = tpr[mask] - fpr[mask]
        best_idx = int(np.argmax(j_scores))
        return float(thresholds[mask][best_idx])

    if strategy_str == "best_f1_val":
        precision, recall, thresholds = precision_recall_curve(y_true_bin, y_score)
        if thresholds.size == 0:
            return float(fixed_threshold)
        # precision/recall have length len(thresholds) + 1
        p = precision[:-1]
        r = recall[:-1]
        f1 = (2.0 * p * r) / (p + r + 1e-12)
        finite_mask = np.isfinite(thresholds)
        if not np.any(finite_mask):
            return float(fixed_threshold)
        best_idx = int(np.argmax(f1[finite_mask]))
        return float(np.clip(thresholds[finite_mask][best_idx], 0.0, 1.0))

    raise ValueError(
        f"Unsupported threshold_strategy={strategy!r}. Expected 'youden_val', "
        "'best_f1_val', 'fixed', or a numeric value."
    )


def compute_drc_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    gt_threshold: float = 0.1,
    compute_curve: bool = True,
    max_curve_points: int = 2000,
) -> Dict[str, Any]:
    """Compute regression and hotspot-classification DRC metrics.

    Returns a dictionary containing:
    - Scalars: ``loss_mse``, ``accuracy``, ``roc_auc``, ``f1_score``, ``tpr``,
      ``fpr``, ``precision``, ``threshold``, ``cm_tn``, ``cm_fp``, ``cm_fn``, ``cm_tp``
    - Array: ``confusion_matrix`` (shape ``(2, 2)``, ``int64``)
    - Optional curves: ``roc_fpr``, ``roc_tpr`` (when ``compute_curve=True``)
    """
    y_true_f = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred_f = np.asarray(y_pred, dtype=np.float64).ravel()

    loss_mse = float(np.mean((y_pred_f - y_true_f) ** 2)) if y_true_f.size > 0 else float("nan")

    y_true_bin = binarize_ground_truth(y_true_f, gt_threshold=gt_threshold)
    y_pred_bin = (y_pred_f >= float(threshold)).astype(np.uint8)

    acc = float(accuracy_score(y_true_bin, y_pred_bin)) if y_true_bin.size > 0 else float("nan")
    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).astype(np.int64)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    tpr_val = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    fpr_val = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    precision_val = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    f1_val = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))

    roc_auc = float("nan")
    roc_fpr: Optional[np.ndarray] = None
    roc_tpr: Optional[np.ndarray] = None

    if y_true_bin.size > 0 and np.unique(y_true_bin).size >= 2:
        roc_auc = float(roc_auc_score(y_true_bin, y_pred_f))
        if compute_curve:
            raw_fpr, raw_tpr, _ = roc_curve(y_true_bin, y_pred_f)
            roc_fpr, roc_tpr = _downsample_curve(raw_fpr, raw_tpr, max_points=max_curve_points)

    result: Dict[str, Any] = {
        "loss_mse": loss_mse,
        "accuracy": acc,
        "roc_auc": roc_auc,
        "f1_score": f1_val,
        "tpr": tpr_val,
        "fpr": fpr_val,
        "precision": precision_val,
        "threshold": float(threshold),
        "cm_tn": tn,
        "cm_fp": fp,
        "cm_fn": fn,
        "cm_tp": tp,
        "confusion_matrix": cm,
    }
    if compute_curve:
        result["roc_fpr"] = roc_fpr
        result["roc_tpr"] = roc_tpr
    return result


def _to_sample_pixel_matrix(arr: np.ndarray) -> np.ndarray:
    """Reshape ``(N, 1, H, W)``, ``(N, H, W)``, or ``(H, W)`` arrays to ``(N, H*W)``."""
    data = np.asarray(arr, dtype=np.float64)
    if data.ndim == 2:
        return data.reshape(1, -1)
    if data.ndim >= 3:
        return data.reshape(data.shape[0], -1)
    return data.reshape(1, -1)


def compute_drc_metrics_multithreshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    gt_threshold: float = 0.1,
    num_pred_thresholds: int = 200,
    compute_curve: bool = True,
) -> Dict[str, Any]:
    """Compute DRC test metrics using a multi-threshold sweep matching ``drc_prediction/test.py``.

    Ground truth is binarized with fixed ``gt_threshold`` (``>=`` if ``> 0`` else ``> 0``).
    Predictions are swept over ``np.linspace(0, 1, endpoint=False, num=num_pred_thresholds)``:
    - Degenerate per-sample rows (``no_negatives | no_positives | no_pred_positives``) are excluded.
    - Confusion matrix counts ``TN, FP, FN, TP`` are summed across all valid ``(sample, threshold)``
      pairs to compute ``accuracy``, ``f1_score``, ``tpr``, ``fpr``, and ``precision``.
    - Macro ``roc_fpr`` / ``roc_tpr`` are averaged across valid samples per threshold and integrated
      via the trapezoidal rule matching ``drc_prediction/utils/metrics.py``.
    """
    y_true_2d = _to_sample_pixel_matrix(y_true)
    y_pred_2d = _to_sample_pixel_matrix(y_pred)
    if y_true_2d.shape != y_pred_2d.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true_2d.shape} and y_pred {y_pred_2d.shape}."
        )

    loss_mse = float(np.mean((y_pred_2d - y_true_2d) ** 2)) if y_true_2d.size > 0 else float("nan")

    num_samples, num_pixels = y_true_2d.shape
    num_thr = int(num_pred_thresholds)
    if num_thr <= 0:
        raise ValueError(f"num_pred_thresholds must be positive, got {num_pred_thresholds}.")

    thresholds = np.linspace(0.0, 1.0, endpoint=False, num=num_thr)
    gt_bin_2d = binarize_ground_truth(y_true_2d, gt_threshold=gt_threshold)

    total_tn = 0
    total_fp = 0
    total_fn = 0
    total_tp = 0

    tpr_sum = np.zeros(num_thr, dtype=np.float64)
    fpr_sum = np.zeros(num_thr, dtype=np.float64)
    valid_count = np.zeros(num_thr, dtype=np.int64)

    for i in range(num_samples):
        pos_mask = gt_bin_2d[i].astype(bool)
        pos_i = int(pos_mask.sum())
        neg_i = num_pixels - pos_i
        # Equivalent to filtering out no_positives and no_negatives
        if pos_i == 0 or neg_i == 0:
            continue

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

        total_tp += int(tp_k[valid_k].sum())
        total_fp += int(fp_k[valid_k].sum())
        total_fn += int(fn_k[valid_k].sum())
        total_tn += int(tn_k[valid_k].sum())

        tpr_sum[valid_k] += tp_k[valid_k] / float(pos_i)
        fpr_sum[valid_k] += fp_k[valid_k] / float(neg_i)
        valid_count[valid_k] += 1

    total = total_tp + total_tn + total_fp + total_fn
    acc = float((total_tp + total_tn) / total) if total > 0 else float("nan")
    f1_denom = (2 * total_tp) + total_fp + total_fn
    f1_val = float((2 * total_tp) / f1_denom) if f1_denom > 0 else 0.0
    tpr_val = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else float("nan")
    fpr_val = float(total_fp / (total_fp + total_tn)) if (total_fp + total_tn) > 0 else float("nan")
    precision_val = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else float("nan")

    cm = np.array([[total_tn, total_fp], [total_fn, total_tp]], dtype=np.int64)

    roc_auc = float("nan")
    roc_fpr_arr: Optional[np.ndarray] = None
    roc_tpr_arr: Optional[np.ndarray] = None

    has_valid = valid_count > 0
    if np.any(has_valid):
        macro_fpr = fpr_sum[has_valid] / valid_count[has_valid]
        macro_tpr = tpr_sum[has_valid] / valid_count[has_valid]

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
            roc_auc += (tpr_list[j] + tpr_list[j + 1]) * (fpr_list[j + 1] - fpr_list[j]) / 2.0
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
        "num_pred_thresholds": num_thr,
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


def aggregate_design_metrics(per_design: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Compute NaN-safe macro averages across designs."""
    keys = ("loss_mse", "accuracy", "roc_auc", "f1_score", "tpr", "threshold")
    aggregated: Dict[str, float] = {}
    for key in keys:
        values = [
            float(m[key])
            for m in per_design.values()
            if key in m and m[key] is not None and not math.isnan(float(m[key]))
        ]
        aggregated[key] = float(np.mean(values)) if values else float("nan")
    return aggregated
