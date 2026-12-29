"""Checkpoint saving and loading in .pth format with full training state."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DDP/DataParallel modules so checkpoints never contain ``module.`` prefixes."""
    if hasattr(model, "module") and isinstance(model.module, nn.Module):
        return model.module
    return model


def save_checkpoint(
    filepath: Union[str, os.PathLike],
    iteration: int,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    sampler: Optional[Any] = None,
    best_val_auc: float = 0.0,
    best_threshold: float = 0.5,
    cfg: Optional[Union[DictConfig, Dict[str, Any]]] = None,
) -> Path:
    """Atomically save a structured URoute checkpoint in ``.pth`` format."""
    target_path = Path(filepath)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    config_payload: Optional[Dict[str, Any]] = None
    if cfg is not None:
        if isinstance(cfg, DictConfig):
            config_payload = OmegaConf.to_container(cfg, resolve=True)
        else:
            config_payload = dict(cfg)

    checkpoint: Dict[str, Any] = {
        "iteration": int(iteration),
        "model_state_dict": _unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "task_loss_history": sampler.state_dict() if sampler is not None else None,
        "best_val_auc": float(best_val_auc),
        "best_threshold": float(best_threshold),
        "config": config_payload,
    }

    # Atomic write via temporary file in the same directory
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}_",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    try:
        torch.save(checkpoint, tmp_name)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise

    logger.info(
        "Saved checkpoint to %s (iter=%d, best_val_auc=%.4f, best_threshold=%.4f).",
        target_path,
        iteration,
        best_val_auc,
        best_threshold,
    )
    return target_path


def load_checkpoint(
    filepath: Union[str, os.PathLike],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    sampler: Optional[Any] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load a URoute ``.pth`` checkpoint and restore model and optional states."""
    target_path = Path(filepath)
    if not target_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {target_path}")

    # weights_only=False required for PyTorch 2.6+ because payload stores config/metadata
    checkpoint = torch.load(str(target_path), map_location=map_location, weights_only=False)

    _unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if sampler is not None and checkpoint.get("task_loss_history") is not None:
        sampler.load_state_dict(checkpoint["task_loss_history"])

    logger.info(
        "Loaded checkpoint from %s (iter=%s, best_val_auc=%s, best_threshold=%s).",
        target_path,
        checkpoint.get("iteration"),
        checkpoint.get("best_val_auc"),
        checkpoint.get("best_threshold"),
    )
    return checkpoint
