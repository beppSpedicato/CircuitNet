"""Aim experiment tracking wrapper and matplotlib artifact helpers."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


def _resolve_repo_path(repo_path: str) -> str:
    """Resolve Aim repository path relative to Hydra's original working directory."""
    if os.path.isabs(repo_path):
        return repo_path
    try:
        from hydra.utils import to_absolute_path

        return to_absolute_path(repo_path)
    except Exception:
        return os.path.abspath(repo_path)


def create_roc_curve_figure(
    fpr: Optional[np.ndarray],
    tpr: Optional[np.ndarray],
    auc_score: float,
    title_label: str = "",
) -> Tuple[Optional[Figure], str]:
    """Create a ROC curve matplotlib ``Figure`` and caption without Aim dependency."""
    if fpr is None or tpr is None or len(fpr) == 0 or len(tpr) == 0:
        return None, ""
    if math.isnan(float(auc_score)) or math.isinf(float(auc_score)):
        return None, ""

    caption = f"ROC {title_label} - AUC={auc_score:.4f}".strip()
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=120)
    try:
        ax.plot(fpr, tpr, color="#1f77b4", lw=2.0, label=f"AUC = {auc_score:.4f}")
        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            color="#7f7f7f",
            lw=1.0,
            linestyle="--",
            label="Random",
        )
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")
        ax.set_title(caption)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig, caption


def create_confusion_matrix_figure(
    cm: Optional[np.ndarray],
    title_label: str = "",
    threshold: Optional[float] = None,
) -> Tuple[Optional[Figure], str]:
    """Create a normalized confusion matrix heatmap ``Figure`` and caption."""
    if cm is None:
        return None, ""

    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0
    )

    tau_str = f" (tau={threshold:.4f})" if threshold is not None else ""
    caption = f"Confusion Matrix {title_label}{tau_str}".strip()

    fig, ax = plt.subplots(figsize=(5.0, 4.5), dpi=120)
    try:
        im = ax.imshow(
            cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        classes = ["Clean (0)", "DRC (1)"]
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Ground Truth Label")

        for i in range(2):
            for j in range(2):
                count = int(cm[i, j])
                pct = cm_norm[i, j] * 100.0
                text_color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(
                    j,
                    i,
                    f"{count}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                )

        ax.set_title(caption)
        fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig, caption


def create_qualitative_maps_figure(
    samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    title_label: str = "",
    feature_title: str = "RUDY_long (ch 2)",
    max_samples: int = 4,
) -> Tuple[Optional[Figure], str]:
    """Create side-by-side ``[feature | Ground Truth DRC | Predicted DRC]`` figure."""
    if not samples:
        return None, ""

    selected = list(samples)[: max(1, int(max_samples))]
    n_rows = len(selected)
    caption = f"Qualitative Maps {title_label}".strip()

    fig, axes = plt.subplots(
        n_rows, 3, figsize=(10.5, 3.2 * n_rows), dpi=110, squeeze=False
    )
    try:
        col_titles = [feature_title, "Ground Truth DRC", "Predicted DRC"]
        for row_idx, (feat_map, gt_map, pred_map, fname) in enumerate(selected):
            panels = [
                (feat_map, "viridis", None, None),
                (gt_map, "inferno", 0.0, 1.0),
                (pred_map, "inferno", 0.0, 1.0),
            ]
            for col_idx, (img, cmap, vmin, vmax) in enumerate(panels):
                ax = axes[row_idx, col_idx]
                im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(col_titles[col_idx], fontsize=10)
                if col_idx == 0:
                    ax.set_ylabel(fname, fontsize=8)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        fig.suptitle(caption, fontsize=11)
        fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig, caption


def _save_figure(fig: Figure, save_path: Union[str, Path]) -> Path:
    """Save a matplotlib figure to ``save_path``, creating parent directories."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


class AimLogger:
    """Thin wrapper over ``aim.Run`` providing uniform logging and plot saving."""

    def __init__(self, cfg: DictConfig, force_disable: bool = False) -> None:
        self.cfg = cfg
        self.aim_cfg = cfg.aim
        self.enabled: bool = bool(self.aim_cfg.enabled) and not bool(force_disable)
        self.log_roc_curve_flag: bool = bool(self.aim_cfg.log_roc_curve)
        self.log_cm_flag: bool = bool(self.aim_cfg.log_confusion_matrix)
        self.log_qual_flag: bool = bool(self.aim_cfg.log_qualitative_maps)
        self.num_qual_samples: int = int(self.aim_cfg.num_qualitative_samples)
        self._run: Any = None
        self._aim_mod: Any = None

        if not self.enabled:
            if force_disable:
                logger.debug("Aim logging disabled on non-main process.")
            else:
                logger.info("Aim logging disabled via configuration.")
            return

        import aim

        self._aim_mod = aim
        repo_abs = _resolve_repo_path(str(self.aim_cfg.repo))
        self._run = aim.Run(
            repo=repo_abs,
            experiment=str(self.aim_cfg.experiment),
            log_system_params=bool(self.aim_cfg.log_system_params),
        )
        self._run["hparams"] = OmegaConf.to_container(cfg, resolve=True)
        logger.info(
            "Aim run initialized (repo=%s, experiment=%s, hash=%s).",
            repo_abs,
            self.aim_cfg.experiment,
            getattr(self._run, "hash", "unknown"),
        )

    def log_scalar(
        self,
        name: str,
        value: float,
        step: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Track a single scalar metric if valid and Aim is enabled."""
        if self._run is None or value is None:
            return
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return
        self._run.track(val, name=name, step=int(step), context=context or {})

    def log_scalars(
        self,
        metrics: Dict[str, Any],
        step: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Track a dictionary of scalar metrics under a shared step and context."""
        if self._run is None:
            return
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
                value, bool
            ):
                self.log_scalar(key, float(value), step=step, context=context)

    def log_roc_curve(
        self,
        fpr: Optional[np.ndarray],
        tpr: Optional[np.ndarray],
        auc_score: float,
        step: int,
        context: Optional[Dict[str, Any]] = None,
        title_label: str = "",
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Render ROC curve, optionally save to ``save_path`` and/or log to Aim."""
        if not self.log_roc_curve_flag:
            return
        if self._run is None and save_path is None:
            return

        fig, caption = create_roc_curve_figure(
            fpr=fpr, tpr=tpr, auc_score=auc_score, title_label=title_label
        )
        if fig is None:
            return
        try:
            if save_path is not None:
                _save_figure(fig, save_path)
            if self._run is not None:
                self._run.track(
                    self._aim_mod.Image(fig, caption=caption),
                    name="roc_curve",
                    step=int(step),
                    context=context or {},
                )
        finally:
            plt.close(fig)

    def log_confusion_matrix(
        self,
        cm: np.ndarray,
        step: int,
        context: Optional[Dict[str, Any]] = None,
        title_label: str = "",
        threshold: Optional[float] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Log confusion matrix scalars to Aim and optionally save/log heatmap image."""
        if cm is None:
            return

        ctx = context or {}
        if self._run is not None:
            tn, fp, fn, tp = (
                int(cm[0, 0]),
                int(cm[0, 1]),
                int(cm[1, 0]),
                int(cm[1, 1]),
            )
            self.log_scalar("cm_tn", tn, step=step, context=ctx)
            self.log_scalar("cm_fp", fp, step=step, context=ctx)
            self.log_scalar("cm_fn", fn, step=step, context=ctx)
            self.log_scalar("cm_tp", tp, step=step, context=ctx)

        if not self.log_cm_flag:
            return
        if self._run is None and save_path is None:
            return

        fig, caption = create_confusion_matrix_figure(
            cm=cm, title_label=title_label, threshold=threshold
        )
        if fig is None:
            return
        try:
            if save_path is not None:
                _save_figure(fig, save_path)
            if self._run is not None:
                self._run.track(
                    self._aim_mod.Image(fig, caption=caption),
                    name="confusion_matrix",
                    step=int(step),
                    context=ctx,
                )
        finally:
            plt.close(fig)

    def log_qualitative_maps(
        self,
        samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, str]],
        step: int,
        context: Optional[Dict[str, Any]] = None,
        title_label: str = "",
        feature_title: str = "RUDY_long (ch 2)",
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Render qualitative maps, optionally save to ``save_path`` and/or log to Aim."""
        if not self.log_qual_flag or not samples:
            return
        if self._run is None and save_path is None:
            return

        fig, caption = create_qualitative_maps_figure(
            samples=samples,
            title_label=title_label,
            feature_title=feature_title,
            max_samples=self.num_qual_samples,
        )
        if fig is None:
            return
        try:
            if save_path is not None:
                _save_figure(fig, save_path)
            if self._run is not None:
                self._run.track(
                    self._aim_mod.Image(fig, caption=caption),
                    name="qualitative_maps",
                    step=int(step),
                    context=context or {},
                )
        finally:
            plt.close(fig)

    def close(self) -> None:
        """Close the underlying Aim run cleanly."""
        if self._run is not None:
            try:
                self._run.close()
            except Exception as exc:
                logger.warning("Error while closing Aim run: %s", exc)
            finally:
                self._run = None

    def __enter__(self) -> "AimLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
