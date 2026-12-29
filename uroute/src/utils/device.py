"""Deterministic seeding and explicit GPU/CPU device resolution."""

from __future__ import annotations

import logging
import os
import random
from typing import Any, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    """Set RNG seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Random seed set to %d.", seed)


def resolve_device(gpu_id: int = 0, device_str: Optional[str] = None) -> torch.device:
    """Resolve execution device from ``gpu_id`` and optional ``device_str``.

    - If ``device_str`` explicitly equals ``"cpu"``, returns CPU without warning.
    - If CUDA is available, validates ``0 <= gpu_id < torch.cuda.device_count()``,
      calls ``torch.cuda.set_device(gpu_id)``, and returns ``cuda:<gpu_id>``.
    - If CUDA is unavailable, falls back to ``cpu`` with an explicit warning.
    """
    if device_str is not None and str(device_str).strip().lower() == "cpu":
        logger.info("Using CPU device as explicitly requested.")
        return torch.device("cpu")

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        if not (0 <= gpu_id < num_gpus):
            raise ValueError(
                f"Invalid gpu_id={gpu_id}. Available CUDA devices: 0..{num_gpus - 1} "
                f"(count={num_gpus})."
            )
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        gpu_name = torch.cuda.get_device_name(gpu_id)
        logger.info("Using GPU device: %s (%s).", device, gpu_name)
        return device

    logger.warning(
        "CUDA is not available on this host. Falling back to CPU "
        "(requested gpu_id=%d, device=%s).",
        gpu_id,
        device_str,
    )
    return torch.device("cpu")


def setup_runtime(cfg: Any) -> torch.device:
    """Initialize deterministic seeds and resolve the target torch.device from Hydra cfg."""
    seed = int(cfg.seed)
    gpu_id = int(cfg.gpu_id)
    device_str = getattr(cfg, "device", None)
    seed_everything(seed)
    return resolve_device(gpu_id=gpu_id, device_str=device_str)
