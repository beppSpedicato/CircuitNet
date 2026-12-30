"""RouteNet model factory supporting both BatchNorm and GroupNorm variants."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .routenet import RouteNet
from .routenet_groupnorm import RouteNetGroupNorm


def build_routenet(model_cfg: Any) -> nn.Module:
    """Instantiate ``RouteNetGroupNorm`` or ``RouteNet`` from a Hydra config node."""
    model_type = str(model_cfg.model_type).strip().lower()
    in_channels = int(model_cfg.in_channels)
    out_channels = int(model_cfg.out_channels)

    if model_type == "routenetgroupnorm":
        return RouteNetGroupNorm(in_channels=in_channels, out_channels=out_channels)
    if model_type == "routenet":
        return RouteNet(in_channels=in_channels, out_channels=out_channels)
    raise ValueError(
        f"Unsupported model_type={model_cfg.model_type!r}. "
        "Expected 'RouteNetGroupNorm' or 'RouteNet'."
    )


__all__ = [
    "RouteNet",
    "RouteNetGroupNorm",
    "build_routenet",
]
