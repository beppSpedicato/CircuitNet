"""Standard single-pass full-test-set RouteNet evaluation engine."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from src.datasets import CircuitNetDRCTestDataset
from src.utils import AimLogger, MultiThresholdDRCMetricAccumulator

logger = logging.getLogger(__name__)

_CIRCUITNET_9CH_NAMES = (
    "macro_region",
    "cell_density",
    "RUDY_long",
    "RUDY_short",
    "RUDY_pin_long",
    "eGR_H_overflow",
    "eGR_V_overflow",
    "GR_H_overflow",
    "GR_V_overflow",
)


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalars/arrays and NaN/Inf floats into JSON-safe values."""
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


class RouteNetEvaluator:
    """Evaluates RouteNet in one standard forward pass over the full test set."""

    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        dataset: CircuitNetDRCTestDataset,
        aim_logger: AimLogger,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.model.eval()
        self.dataset = dataset
        self.aim_logger = aim_logger
        self.device = device

        self.batch_size = int(cfg.test.batch_size)
        self.gt_threshold = float(cfg.test.gt_threshold)
        self.num_pred_thresholds = int(cfg.test.num_pred_thresholds)
        self.save_json = bool(cfg.test.save_json)
        self.log_interval = int(cfg.test.log_interval)
        self.model_type = str(cfg.model.model_type)
        self.qual_channel = int(cfg.aim.qualitative_feature_channel)

    def _feature_panel_title(self, num_channels: int) -> str:
        ch = max(0, min(self.qual_channel, num_channels - 1))
        if num_channels == len(_CIRCUITNET_9CH_NAMES):
            return f"{_CIRCUITNET_9CH_NAMES[ch]} (ch {ch})"
        return f"Feature (ch {ch})"

    def _write_json_summary(self, metrics: Dict[str, Any]) -> Path:
        output_dir = Path(str(self.cfg.paths.output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "test_results.json"

        filtered_metrics = {
            k: v for k, v in metrics.items() if k not in ("roc_fpr", "roc_tpr")
        }
        payload = {
            "metadata": {
                "model_type": self.model_type,
                "in_channels": int(self.cfg.model.in_channels),
                "out_channels": int(self.cfg.model.out_channels),
                "checkpoint_path": str(self.cfg.test.checkpoint_path),
                "data_root": str(self.cfg.dataset.data_root),
                "ann_file": str(self.cfg.dataset.ann_file)
                if self.cfg.dataset.ann_file
                else None,
                "test_designs": list(self.dataset.design_names)
                if self.dataset.design_names
                else None,
                "normalize_label": bool(self.dataset.normalize_label),
                "image_size": int(self.dataset.image_size),
                "batch_size": self.batch_size,
                "gt_threshold": self.gt_threshold,
                "num_pred_thresholds": self.num_pred_thresholds,
                "seed": int(self.cfg.seed),
            },
            "metrics": _json_safe(filtered_metrics),
        }

        with out_path.open("w", encoding="utf-8") as fout:
            json.dump(payload, fout, indent=2)
        logger.info("Saved JSON evaluation summary to %s.", out_path)
        return out_path

    def evaluate(self) -> Dict[str, Any]:
        """Run a single streaming forward pass over the entire test dataset."""
        loader = self.dataset.get_dataloader(batch_size=self.batch_size)
        num_batches = len(loader)
        logger.info(
            "=== Full test-set RouteNet evaluation (model=%s, n=%d, batches=%d, batch_size=%d, normalize_label=%s) ===",
            self.model_type,
            len(self.dataset),
            num_batches,
            self.batch_size,
            self.dataset.normalize_label,
        )

        accumulator = MultiThresholdDRCMetricAccumulator(
            gt_threshold=self.gt_threshold,
            num_pred_thresholds=self.num_pred_thresholds,
        )

        qual_samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        max_qual = int(self.cfg.aim.num_qualitative_samples)
        feature_title = self._feature_panel_title(int(self.cfg.model.in_channels))

        with torch.no_grad():
            for batch_idx, (query_x, query_y, filenames) in enumerate(loader, start=1):
                query_x = query_x.to(self.device, non_blocking=True)
                preds = self.model(query_x)

                preds_np = preds.detach().cpu().numpy().astype(np.float32)
                targets_np = query_y.numpy().astype(np.float32)
                accumulator.update(targets_np, preds_np)

                if self.cfg.aim.log_qualitative_maps and len(qual_samples) < max_qual:
                    qx_np = query_x.detach().cpu().numpy()
                    ch = max(0, min(self.qual_channel, qx_np.shape[1] - 1))
                    feature_title = self._feature_panel_title(qx_np.shape[1])
                    for idx, fname in enumerate(filenames):
                        if len(qual_samples) >= max_qual:
                            break
                        qual_samples.append(
                            (qx_np[idx, ch], targets_np[idx, 0], preds_np[idx, 0], fname)
                        )

                if self.log_interval > 0 and (
                    batch_idx % self.log_interval == 0 or batch_idx == num_batches
                ):
                    logger.info(
                        "Progress: batch %d/%d (%d/%d samples).",
                        batch_idx,
                        num_batches,
                        accumulator.num_samples,
                        len(self.dataset),
                    )

        metrics = accumulator.compute(compute_curve=bool(self.cfg.aim.log_roc_curve))

        ctx: Dict[str, Any] = {
            "subset": "test",
            "model": self.model_type,
        }
        self.aim_logger.log_scalars(
            {
                "loss_mse": metrics["loss_mse"],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "f1_score": metrics["f1_score"],
                "tpr": metrics["tpr"],
            },
            step=0,
            context=ctx,
        )

        label = f"FULL ({self.model_type}, n={metrics['num_samples']})"
        if not math.isnan(metrics["roc_auc"]):
            self.aim_logger.log_roc_curve(
                fpr=metrics.get("roc_fpr"),
                tpr=metrics.get("roc_tpr"),
                auc_score=metrics["roc_auc"],
                step=0,
                context=ctx,
                title_label=label,
            )
        self.aim_logger.log_confusion_matrix(
            cm=metrics["confusion_matrix"],
            step=0,
            context=ctx,
            title_label=label,
            threshold=None,
        )
        if qual_samples:
            self.aim_logger.log_qualitative_maps(
                samples=qual_samples,
                step=0,
                context=ctx,
                title_label=label,
                feature_title=feature_title,
            )

        logger.info(
            "[Test FULL | n=%d (valid_gt=%d)] acc=%.4f | roc_auc=%.4f | f1=%.4f | tpr=%.4f | mse=%.6f | gt_thr=%.3f | n_thr=%d",
            metrics["num_samples"],
            metrics["num_valid_gt_samples"],
            metrics["accuracy"],
            metrics["roc_auc"],
            metrics["f1_score"],
            metrics["tpr"],
            metrics["loss_mse"],
            self.gt_threshold,
            self.num_pred_thresholds,
        )

        if self.save_json:
            self._write_json_summary(metrics)

        return metrics

    def run_all(self) -> Dict[str, Any]:
        """Alias executing full-test-set evaluation."""
        return self.evaluate()
