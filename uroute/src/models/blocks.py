"""Building blocks for URoute (normalization factory and ResBlock)."""

from __future__ import annotations

import torch
import torch.nn as nn


def build_norm(
    norm_type: str,
    num_channels: int,
    num_groups: int = 8,
) -> nn.Module:
    """Create a 2D normalization layer avoiding BatchNorm covariate shift by default."""
    kind = str(norm_type).strip().lower()
    if kind in ("groupnorm", "gn"):
        groups = min(int(num_groups), int(num_channels))
        while groups > 1 and num_channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(num_groups=groups, num_channels=num_channels)
    if kind in ("batchnorm", "bn"):
        return nn.BatchNorm2d(num_channels)
    if kind in ("instancenorm", "in"):
        return nn.InstanceNorm2d(num_channels, affine=True)
    if kind in ("none", "identity", ""):
        return nn.Identity()
    raise ValueError(
        f"Unsupported norm_type={norm_type!r}. "
        "Expected 'groupnorm', 'batchnorm', 'instancenorm', or 'none'."
    )


class ResBlock(nn.Module):
    """Residual block: Conv3x3 -> Norm -> ReLU -> Conv3x3 -> Norm + Skip -> ReLU.

    Uses an identity skip when ``in_channels == out_channels``, otherwise a
    ``1x1`` convolution projection (e.g., Decoder Fusion blocks ``128 -> 64``).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_type: str = "groupnorm",
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.norm1 = build_norm(norm_type, out_channels, num_groups=num_groups)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.norm2 = build_norm(norm_type, out_channels, num_groups=num_groups)

        if in_channels == out_channels:
            self.skip: nn.Module = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.relu(out + identity)
        return out
