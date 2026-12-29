"""Deterministic seeding and explicit GPU/CPU device resolution."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DistributedInfo:
    """Process-group metadata for single-GPU or multi-GPU DDP training."""

    is_distributed: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_main_process: bool = True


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


def init_distributed(cfg: Any) -> Tuple[torch.device, DistributedInfo]:
    """Initialize single-process runtime or PyTorch DDP process group (via ``torchrun``).

    When launched with ``torchrun --nproc_per_node=N train.py ...``, reads
    ``WORLD_SIZE``, ``RANK``, and ``LOCAL_RANK`` from the environment and selects
    ``nccl`` (on CUDA) or ``gloo`` (on CPU). All ranks share ``cfg.seed`` so initial
    weights and Importance Sampling task draws stay synchronized.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        device = setup_runtime(cfg)
        return device, DistributedInfo(
            is_distributed=False,
            rank=0,
            local_rank=0,
            world_size=1,
            is_main_process=True,
        )

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device_str = getattr(cfg, "device", None)
    force_cpu = device_str is not None and str(device_str).strip().lower() == "cpu"

    seed_everything(int(cfg.seed))

    if not force_cpu and torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        if not (0 <= local_rank < num_gpus):
            raise ValueError(
                f"Invalid LOCAL_RANK={local_rank}. Visible CUDA devices: 0..{num_gpus - 1} "
                f"(count={num_gpus})."
            )
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
        gpu_name = torch.cuda.get_device_name(local_rank)
        logger.info(
            "DDP rank %d/%d using GPU %s (%s).",
            rank,
            world_size,
            device,
            gpu_name,
        )
    else:
        device = torch.device("cpu")
        backend = "gloo"
        logger.warning(
            "DDP rank %d/%d running on CPU with backend='gloo'.",
            rank,
            world_size,
        )

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    return device, DistributedInfo(
        is_distributed=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_main_process=(rank == 0),
    )


def cleanup_distributed(dist_info: DistributedInfo) -> None:
    """Destroy the DDP process group cleanly when running distributed."""
    if dist_info.is_distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
