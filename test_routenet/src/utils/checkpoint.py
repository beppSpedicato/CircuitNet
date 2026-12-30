"""Flexible RouteNet .pth checkpoint loader with shape and norm validation."""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _extract_state_dict(raw_ckpt: Any, filepath: Path) -> Mapping[str, torch.Tensor]:
    """Extract a model state_dict from common PyTorch/CircuitNet checkpoint layouts."""
    if not isinstance(raw_ckpt, Mapping):
        raise ValueError(
            f"Unsupported checkpoint payload type {type(raw_ckpt).__name__} in {filepath}. "
            "Expected a dict containing 'state_dict', 'model_state_dict', or raw tensors."
        )

    if "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], Mapping):
        return raw_ckpt["state_dict"]
    if "model_state_dict" in raw_ckpt and isinstance(raw_ckpt["model_state_dict"], Mapping):
        return raw_ckpt["model_state_dict"]
    if raw_ckpt and all(isinstance(v, torch.Tensor) for v in raw_ckpt.values()):
        return raw_ckpt

    raise ValueError(
        f"Could not find a state_dict in checkpoint {filepath}. "
        f"Top-level keys: {sorted(str(k) for k in raw_ckpt.keys())}"
    )


def _strip_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    """Strip leading ``module.`` prefixes added by DataParallel/DDP."""
    cleaned: OrderedDict[str, torch.Tensor] = OrderedDict()
    stripped_count = 0
    for key, value in state_dict.items():
        if key.startswith("module."):
            cleaned[key[len("module.") :]] = value
            stripped_count += 1
        else:
            cleaned[key] = value
    if stripped_count > 0:
        logger.info("Stripped 'module.' prefix from %d checkpoint key(s).", stripped_count)
    return cleaned


def load_routenet_checkpoint(
    filepath: Union[str, os.PathLike],
    model: nn.Module,
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a RouteNet/RouteNetGroupNorm ``.pth`` checkpoint and verify compatibility."""
    target_path = Path(filepath)
    if not target_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {target_path}")

    # weights_only=False required on PyTorch 2.6+ for checkpoints containing metadata/config
    raw_ckpt = torch.load(str(target_path), map_location=map_location, weights_only=False)
    state_dict = _strip_module_prefix(_extract_state_dict(raw_ckpt, target_path))

    # Validate input channel count on the first encoder convolution
    first_conv_key = "encoder.c1.main.0.weight"
    model_sd = model.state_dict()
    if first_conv_key in state_dict and first_conv_key in model_sd:
        ckpt_in_ch = int(state_dict[first_conv_key].shape[1])
        model_in_ch = int(model_sd[first_conv_key].shape[1])
        if ckpt_in_ch != model_in_ch:
            raise ValueError(
                f"Input channel mismatch for checkpoint {target_path}: "
                f"checkpoint expects in_channels={ckpt_in_ch}, "
                f"but model was configured with in_channels={model_in_ch}."
            )

    # Helpful diagnostic if BatchNorm vs GroupNorm variant is mismatched
    ckpt_has_bn = any("running_mean" in k or "running_var" in k for k in state_dict)
    model_has_bn = any("running_mean" in k or "running_var" in k for k in model_sd)
    if ckpt_has_bn != model_has_bn:
        expected_type = "RouteNet" if ckpt_has_bn else "RouteNetGroupNorm"
        raise ValueError(
            f"Normalization mismatch loading {target_path}: checkpoint appears to be "
            f"{'BatchNorm (RouteNet)' if ckpt_has_bn else 'GroupNorm (RouteNetGroupNorm)'}, "
            f"but model is {model.__class__.__name__}. "
            f"Try overriding model.model_type={expected_type}."
        )

    incompatible = model.load_state_dict(state_dict, strict=strict)
    if not strict and (incompatible.missing_keys or incompatible.unexpected_keys):
        logger.warning(
            "Non-strict checkpoint load: missing=%s, unexpected=%s",
            incompatible.missing_keys,
            incompatible.unexpected_keys,
        )

    logger.info(
        "Loaded %s checkpoint from %s (%d tensor keys).",
        model.__class__.__name__,
        target_path,
        len(state_dict),
    )
    return {"filepath": str(target_path), "num_keys": len(state_dict)}
