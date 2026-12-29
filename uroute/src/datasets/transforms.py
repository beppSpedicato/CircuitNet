"""Independent geometric data augmentation for Query and Support sets."""

from __future__ import annotations

import random
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F


def _translate_zero_pad(tensor: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Translate a ``(..., H, W)`` tensor by ``(dy, dx)`` pixels with zero padding."""
    if dy == 0 and dx == 0:
        return tensor

    h, w = tensor.shape[-2], tensor.shape[-1]
    pad_left = max(dx, 0)
    pad_right = max(-dx, 0)
    pad_top = max(dy, 0)
    pad_bottom = max(-dy, 0)

    padded = F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)
    y_start = pad_bottom
    x_start = pad_right
    return padded[..., y_start : y_start + h, x_start : x_start + w].contiguous()


class GeometricAugmentation:
    """Applies random discrete rotation, flips, and zero-padded translation.

    The same transformation is applied to ``(x, y)`` within a single sample to
    preserve spatial alignment. In meta-training, invoke separately on Query
    and Support samples.
    """

    def __init__(
        self,
        enabled: bool = True,
        rotate90: bool = True,
        hflip: bool = True,
        vflip: bool = True,
        max_translate_ratio: float = 0.10,
    ) -> None:
        self.enabled = bool(enabled)
        self.rotate90 = bool(rotate90)
        self.hflip = bool(hflip)
        self.vflip = bool(vflip)
        self.max_translate_ratio = float(max_translate_ratio)
        if not (0.0 <= self.max_translate_ratio < 1.0):
            raise ValueError(
                f"max_translate_ratio must be in [0, 1), got {self.max_translate_ratio}."
            )

    @classmethod
    def from_config(cls, aug_cfg: Any) -> "GeometricAugmentation":
        """Instantiate ``GeometricAugmentation`` from a Hydra/OmegaConf node."""
        return cls(
            enabled=bool(aug_cfg.enabled),
            rotate90=bool(aug_cfg.rotate90),
            hflip=bool(aug_cfg.hflip),
            vflip=bool(aug_cfg.vflip),
            max_translate_ratio=float(aug_cfg.max_translate_ratio),
        )

    def __call__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        rng: Optional[random.Random] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform a single aligned ``(x, y)`` pair of shape ``(C, H, W)``."""
        if not self.enabled:
            return x, y

        gen = rng if rng is not None else random
        x_aug = x
        y_aug = y

        if self.rotate90:
            k = gen.randint(0, 3)
            if k > 0:
                x_aug = torch.rot90(x_aug, k=k, dims=(-2, -1))
                y_aug = torch.rot90(y_aug, k=k, dims=(-2, -1))

        if self.hflip and gen.random() < 0.5:
            x_aug = torch.flip(x_aug, dims=(-1,))
            y_aug = torch.flip(y_aug, dims=(-1,))

        if self.vflip and gen.random() < 0.5:
            x_aug = torch.flip(x_aug, dims=(-2,))
            y_aug = torch.flip(y_aug, dims=(-2,))

        if self.max_translate_ratio > 0.0:
            h, w = x_aug.shape[-2], x_aug.shape[-1]
            max_dy = int(round(self.max_translate_ratio * h))
            max_dx = int(round(self.max_translate_ratio * w))
            dy = gen.randint(-max_dy, max_dy) if max_dy > 0 else 0
            dx = gen.randint(-max_dx, max_dx) if max_dx > 0 else 0
            if dy != 0 or dx != 0:
                x_aug = _translate_zero_pad(x_aug, dy=dy, dx=dx)
                y_aug = _translate_zero_pad(y_aug, dy=dy, dx=dx)

        return x_aug.contiguous(), y_aug.contiguous()
