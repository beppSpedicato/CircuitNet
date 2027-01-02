"""RouteNet evaluation engine supporting full-test-set and per-design evaluation."""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf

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


def _cfg_bool(cfg: Any, section: str, key: str, default: bool) -> bool:
    """Read a boolean config flag defensively via OmegaConf or attribute fallback."""
    val = None
    try:
        val = OmegaConf.select(cfg, f"{section}.{key}", default=None)
    except Exception:
        val = None
    if val is None:
        sec = getattr(cfg, section, None)
        val = getattr(sec, key, None) if sec is not None else None
    return bool(default) if val is None else bool(val)


def sanitize_design_dir_name(design_name: str) -> str:
    """Sanitize a design name into a safe single directory component."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(design_name)).lstrip(".")
    if not cleaned or cleaned in (".", ".."):
        return "design"
    return cleaned


def build_design_dir_map(design_names: Sequence[str]) -> Dict[str, str]:
    """Map each design name to a collision-free sanitized subdirectory name."""
    mapping: Dict[str, str] = {}
    used_names: Set[str] = set()
    for design_name in design_names:
        base = sanitize_design_dir_name(design_name)
        candidate = base
        suffix = 2
        while candidate in used_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_names.add(candidate)
        mapping[design_name] = candidate
    return mapping


@contextmanager
def _per_design_log_handler(log_path: Path) -> Iterator[None]:
    """Attach a temporary root ``FileHandler`` for standalone per-design logging."""
    root_logger = logging.getLogger()
    formatter: Optional[logging.Formatter] = None
    for handler in root_logger.handlers:
        if isinstance(handler, logging.FileHandler) and handler.formatter is not None:
            formatter = handler.formatter
            break
    if formatter is None:
        for handler in root_logger.handlers:
            if handler.formatter is not None:
                formatter = handler.formatter
                break
    if formatter is None:
        formatter = logging.Formatter(
            "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(str(log_path), mode="w", encoding="utf-8")
    file_handler.setLevel(logging.NOTSET)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    try:
        yield
    finally:
        try:
            file_handler.flush()
        finally:
            root_logger.removeHandler(file_handler)
            file_handler.close()


class RouteNetEvaluator:
    """Evaluates RouteNet over the full test set and/or per-design subsets."""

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
        self.eval_full = _cfg_bool(cfg, "test", "eval_full", True)
        self.eval_per_design = _cfg_bool(cfg, "test", "eval_per_design", True)
        self.save_json = _cfg_bool(cfg, "test", "save_json", True)
        self.save_plots = _cfg_bool(cfg, "test", "save_plots", True)
        self.log_interval = int(cfg.test.log_interval)
        self.model_type = str(cfg.model.model_type)
        self.qual_channel = int(cfg.aim.qualitative_feature_channel)

    def _feature_panel_title(self, num_channels: int) -> str:
        ch = max(0, min(self.qual_channel, num_channels - 1))
        if num_channels == len(_CIRCUITNET_9CH_NAMES):
            return f"{_CIRCUITNET_9CH_NAMES[ch]} (ch {ch})"
        return f"Feature (ch {ch})"

    def _write_json_summary(
        self,
        metrics: Dict[str, Any],
        out_path: Path,
        design_name: Optional[str] = None,
    ) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        filtered_metrics = {
            k: v for k, v in metrics.items() if k not in ("roc_fpr", "roc_tpr")
        }
        metadata: Dict[str, Any] = {
            "model_type": self.model_type,
            "in_channels": int(self.cfg.model.in_channels),
            "out_channels": int(self.cfg.model.out_channels),
            "checkpoint_path": str(self.cfg.test.checkpoint_path),
            "data_root": str(self.cfg.dataset.data_root),
            "ann_file": str(self.cfg.dataset.ann_file)
            if self.cfg.dataset.ann_file
            else None,
            "test_designs": (
                [design_name]
                if design_name is not None
                else (
                    list(self.dataset.design_names)
                    if self.dataset.design_names
                    else None
                )
            ),
            "normalize_label": bool(self.dataset.normalize_label),
            "image_size": int(self.dataset.image_size),
            "batch_size": self.batch_size,
            "gt_threshold": self.gt_threshold,
            "num_pred_thresholds": self.num_pred_thresholds,
            "seed": int(self.cfg.seed),
        }
        if design_name is not None:
            metadata["design_name"] = design_name

        payload = {
            "metadata": metadata,
            "metrics": _json_safe(filtered_metrics),
        }

        with out_path.open("w", encoding="utf-8") as fout:
            json.dump(payload, fout, indent=2)
        logger.info("Saved JSON evaluation summary to %s.", out_path)
        return out_path

    def _evaluate_loader(
        self,
        loader: DataLoader,
        total_samples: int,
        scope_label: str,
        aim_context: Dict[str, Any],
        log_prefix: str,
        json_path: Optional[Path],
        plot_dir: Optional[Path],
        design_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run one streaming forward evaluation pass over ``loader``."""
        num_batches = len(loader)
        if design_name is None:
            logger.info(
                "=== Full test-set RouteNet evaluation (model=%s, n=%d, batches=%d, batch_size=%d, normalize_label=%s) ===",
                self.model_type,
                total_samples,
                num_batches,
                self.batch_size,
                self.dataset.normalize_label,
            )
        else:
            logger.info(
                "=== Per-design RouteNet evaluation (design=%s, model=%s, n=%d, batches=%d, batch_size=%d, normalize_label=%s) ===",
                design_name,
                self.model_type,
                total_samples,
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
                    prefix = f"{log_prefix} " if log_prefix else ""
                    logger.info(
                        "%sProgress: batch %d/%d (%d/%d samples).",
                        prefix,
                        batch_idx,
                        num_batches,
                        accumulator.num_samples,
                        total_samples,
                    )

        metrics = accumulator.compute(compute_curve=bool(self.cfg.aim.log_roc_curve))

        self.aim_logger.log_scalars(
            {
                "loss_mse": metrics["loss_mse"],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "f1_score": metrics["f1_score"],
                "tpr": metrics["tpr"],
            },
            step=0,
            context=aim_context,
        )

        label = f"{scope_label} ({self.model_type}, n={metrics['num_samples']})"
        roc_save_path = (
            (plot_dir / "roc_curve.png")
            if (plot_dir is not None and self.save_plots)
            else None
        )
        cm_save_path = (
            (plot_dir / "confusion_matrix.png")
            if (plot_dir is not None and self.save_plots)
            else None
        )
        qual_save_path = (
            (plot_dir / "qualitative_maps.png")
            if (plot_dir is not None and self.save_plots)
            else None
        )

        if not math.isnan(metrics["roc_auc"]):
            self.aim_logger.log_roc_curve(
                fpr=metrics.get("roc_fpr"),
                tpr=metrics.get("roc_tpr"),
                auc_score=metrics["roc_auc"],
                step=0,
                context=aim_context,
                title_label=label,
                save_path=roc_save_path,
            )
        self.aim_logger.log_confusion_matrix(
            cm=metrics["confusion_matrix"],
            step=0,
            context=aim_context,
            title_label=label,
            threshold=None,
            save_path=cm_save_path,
        )
        if qual_samples:
            self.aim_logger.log_qualitative_maps(
                samples=qual_samples,
                step=0,
                context=aim_context,
                title_label=label,
                feature_title=feature_title,
                save_path=qual_save_path,
            )

        summary_scope = "FULL" if design_name is None else f"design={design_name}"
        logger.info(
            "[Test %s | n=%d (valid_gt=%d)] acc=%.4f | roc_auc=%.4f | f1=%.4f | tpr=%.4f | mse=%.6f | gt_thr=%.3f | n_thr=%d",
            summary_scope,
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

        if self.save_json and json_path is not None:
            self._write_json_summary(metrics, out_path=json_path, design_name=design_name)

        return metrics

    def evaluate_full(self) -> Dict[str, Any]:
        """Run pooled evaluation across the full test dataset."""
        output_dir = Path(str(self.cfg.paths.output_dir))
        loader = self.dataset.get_dataloader(batch_size=self.batch_size)
        ctx: Dict[str, Any] = {
            "subset": "test",
            "model": self.model_type,
        }
        return self._evaluate_loader(
            loader=loader,
            total_samples=len(self.dataset),
            scope_label="FULL",
            aim_context=ctx,
            log_prefix="",
            json_path=output_dir / "test_results.json",
            plot_dir=output_dir,
            design_name=None,
        )

    def evaluate_design(
        self,
        design_name: str,
        indices: Optional[Sequence[int]] = None,
        safe_dir_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run isolated evaluation for a single design identity."""
        if indices is None:
            design_indices = self.dataset.get_design_indices().get(design_name)
            if not design_indices:
                raise ValueError(
                    f"No samples found for design '{design_name}' in test dataset."
                )
            indices = design_indices
        elif len(indices) == 0:
            raise ValueError(
                f"Cannot evaluate design '{design_name}' with empty index list."
            )

        dir_name = (
            safe_dir_name
            if safe_dir_name is not None
            else sanitize_design_dir_name(design_name)
        )
        output_dir = Path(str(self.cfg.paths.output_dir))
        design_dir = output_dir / "designs" / dir_name

        loader = self.dataset.get_subset_dataloader(
            indices=indices,
            batch_size=self.batch_size,
        )
        ctx: Dict[str, Any] = {
            "subset": "test",
            "model": self.model_type,
            "design": design_name,
        }
        with _per_design_log_handler(design_dir / "test.log"):
            return self._evaluate_loader(
                loader=loader,
                total_samples=len(indices),
                scope_label=design_name,
                aim_context=ctx,
                log_prefix=f"[design={design_name}]",
                json_path=design_dir / "test_results.json",
                plot_dir=design_dir,
                design_name=design_name,
            )

    def evaluate(self) -> Dict[str, Any]:
        """Execute full-test-set and/or per-design evaluations per configuration."""
        if not self.eval_full and not self.eval_per_design:
            raise ValueError(
                "At least one of test.eval_full or test.eval_per_design must be true."
            )

        full_metrics: Optional[Dict[str, Any]] = None
        design_results: Dict[str, Dict[str, Any]] = {}

        if self.eval_full:
            full_metrics = self.evaluate_full()

        if self.eval_per_design:
            design_indices = self.dataset.get_design_indices()
            dir_map = build_design_dir_map(list(design_indices.keys()))
            for design_name, indices in design_indices.items():
                design_results[design_name] = self.evaluate_design(
                    design_name=design_name,
                    indices=indices,
                    safe_dir_name=dir_map[design_name],
                )

        logger.info(
            "Evaluation summary: eval_full=%s, eval_per_design=%s (%d design(s) evaluated: %s).",
            self.eval_full,
            self.eval_per_design,
            len(design_results),
            list(design_results.keys()),
        )
        return {
            "full": full_metrics,
            "designs": design_results,
        }

    def run_all(self) -> Dict[str, Any]:
        """Alias executing configured evaluations (full and/or per-design)."""
        return self.evaluate()
