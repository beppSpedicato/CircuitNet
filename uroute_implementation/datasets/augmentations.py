"""Joint spatial augmentations for URoute query and support feature-label pairs."""

from typing import Optional, Tuple

import numpy as np


def _shift_zero_pad(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate a CHW array by (dy, dx) pixels using zero-padding (no wrap-around)."""
    if dy == 0 and dx == 0:
        return arr
    c, h, w = arr.shape
    out = np.zeros_like(arr)

    if dy >= 0:
        src_y = slice(0, max(0, h - dy))
        dst_y = slice(dy, h)
    else:
        src_y = slice(-dy, h)
        dst_y = slice(0, max(0, h + dy))

    if dx >= 0:
        src_x = slice(0, max(0, w - dx))
        dst_x = slice(dx, w)
    else:
        src_x = slice(-dx, w)
        dst_x = slice(0, max(0, w + dx))

    if src_y.stop > src_y.start and src_x.stop > src_x.start:
        out[:, dst_y, dst_x] = arr[:, src_y, src_x]
    return out


class JointRoutabilityAugment:
    """Apply identical random rotation, flip, and translation to (feature, label).

    Per URoute Algorithm 1 (line 5), call this *independently* for the query pair
    and for each support pair so the Cross-Matching Module learns spatially
    invariant matching instead of coordinate memorization.
    """

    def __init__(
        self,
        enabled: bool = True,
        max_shift_frac: float = 0.1,
        rot90: bool = True,
        hflip: bool = True,
        vflip: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_shift_frac = float(max_shift_frac)
        self.rot90 = bool(rot90)
        self.hflip = bool(hflip)
        self.vflip = bool(vflip)
        self._rng = np.random.default_rng(seed)

    def __call__(
        self,
        feature: np.ndarray,
        label: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transform CHW ``feature`` and (1, H, W) ``label`` identically."""
        feat = np.asarray(feature, dtype=np.float32)
        lab = np.asarray(label, dtype=np.float32)

        if not self.enabled:
            return np.ascontiguousarray(feat), np.ascontiguousarray(lab)

        if feat.ndim != 3 or lab.ndim != 3:
            raise ValueError(
                f"Expected 3D CHW arrays, got feature={feat.shape}, label={lab.shape}"
            )
        if feat.shape[1:] != lab.shape[1:]:
            raise ValueError(
                f"Spatial mismatch: feature={feat.shape}, label={lab.shape}"
            )

        gen = self._rng if rng is None else rng

        if self.rot90:
            k = int(gen.integers(0, 4))
            if k:
                feat = np.rot90(feat, k=k, axes=(1, 2))
                lab = np.rot90(lab, k=k, axes=(1, 2))

        if self.hflip and gen.random() < 0.5:
            feat = feat[:, :, ::-1]
            lab = lab[:, :, ::-1]

        if self.vflip and gen.random() < 0.5:
            feat = feat[:, ::-1, :]
            lab = lab[:, ::-1, :]

        if self.max_shift_frac > 0.0:
            _, h, w = feat.shape
            max_shift = int(round(min(h, w) * self.max_shift_frac))
            if max_shift > 0:
                dy = int(gen.integers(-max_shift, max_shift + 1))
                dx = int(gen.integers(-max_shift, max_shift + 1))
                feat = _shift_zero_pad(feat, dy, dx)
                lab = _shift_zero_pad(lab, dy, dx)

        return np.ascontiguousarray(feat, dtype=np.float32), np.ascontiguousarray(
            lab, dtype=np.float32
        )
