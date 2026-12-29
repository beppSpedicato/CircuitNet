"""CircuitNet DRC meta-learning dataset with deterministic d_s/d_v/d_t splits."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .transforms import GeometricAugmentation

logger = logging.getLogger(__name__)

_N28_DESIGN_RE = re.compile(r"^\d{1,5}-(?P<design>.+?)-\d(?:-|$)")
_N28_PREFIX_RE = re.compile(r"^\d{1,5}-")
_SEPARATORS = ("-", "_", ".")


def extract_design_name(file_path: str) -> Optional[str]:
    """Extract design name from a CircuitNet DRC sample filename.

    Supports both naming formats used in CircuitNet:
    - N14-style: ``<design-name>_<rest>.npy`` (separator ``_``, internal ``-``)
    - N28-style: ``<id>-<design-name>-<macro_count>-<rest>.npy``
    """
    stem = os.path.splitext(os.path.basename(file_path))[0]
    if "_" in stem:
        return stem.split("_", 1)[0]
    match = _N28_DESIGN_RE.match(stem)
    if match:
        return match.group("design")
    return None


def match_design_name(
    file_path: str,
    target_designs: Sequence[str],
) -> Optional[str]:
    """Match a filename to one of ``target_designs`` (case-insensitive).

    First attempts an exact case-insensitive match on ``extract_design_name``.
    If that does not hit a requested design, falls back to longest-name-first
    prefix matching on the stem (and N28-ID-stripped stem) respecting separator
    boundaries (``-``, ``_``, ``.``, or end-of-stem) so ``RISCY`` never swallows
    ``RISCY-a`` or ``RISCY-FPU``.
    """
    lookup = {d.lower(): d for d in target_designs}
    extracted = extract_design_name(file_path)
    if extracted is not None:
        canonical = lookup.get(extracted.lower())
        if canonical is not None:
            return canonical

    stem = os.path.splitext(os.path.basename(file_path))[0]
    candidates = [stem.lower()]
    stripped = _N28_PREFIX_RE.sub("", stem)
    if stripped != stem:
        candidates.append(stripped.lower())

    sorted_designs = sorted(target_designs, key=len, reverse=True)
    for cand in candidates:
        for design in sorted_designs:
            d_low = design.lower()
            if cand == d_low:
                return design
            if cand.startswith(d_low) and len(cand) > len(d_low):
                next_char = cand[len(d_low)]
                if next_char in _SEPARATORS:
                    return design
    return None


def compute_split_sizes(
    total: int,
    support_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    min_support: int = 5,
) -> Tuple[int, int, int]:
    """Compute ``(n_support, n_val, n_test)`` with scarce-design safety rule.

    Ensures:
    - ``n_val >= 1`` and ``n_test >= 1``
    - ``n_support >= min(max(min_support, floor(support_ratio * total)), total - 2)``
    - ``n_support + n_val + n_test == total``

    Example: for ``M=11`` with ``60/20/20`` -> ``(7, 2, 2)``.
    """
    if total < 3:
        raise ValueError(
            f"Design has only {total} sample(s); at least 3 are required for d_s/d_v/d_t split."
        )

    ratio_sum = support_ratio + val_ratio + test_ratio
    if ratio_sum <= 0.0:
        raise ValueError("split_ratios must sum to a positive value.")
    r_s = support_ratio / ratio_sum
    r_v = val_ratio / ratio_sum
    r_t = test_ratio / ratio_sum

    n_v = max(1, int(math.floor(r_v * total)))
    n_t = max(1, int(math.floor(r_t * total)))
    n_s = total - n_v - n_t

    target_min_s = min(max(int(min_support), int(math.floor(r_s * total))), total - 2)
    while n_s < target_min_s and (n_v > 1 or n_t > 1):
        if n_v >= n_t and n_v > 1:
            n_v -= 1
        elif n_t > 1:
            n_t -= 1
        n_s = total - n_v - n_t

    assert n_s >= 1 and n_v >= 1 and n_t >= 1 and (n_s + n_v + n_t == total)
    return n_s, n_v, n_t


def _to_chw_feature(
    arr: np.ndarray,
    expected_channels: int = 4,
    image_size: int = 256,
) -> torch.Tensor:
    """Convert raw feature ``.npy`` array to ``float32`` tensor ``(C, H, W)``."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D feature array, got shape {arr.shape}.")

    if arr.shape[0] == expected_channels:
        tensor = torch.from_numpy(np.ascontiguousarray(arr))
    elif arr.shape[-1] == expected_channels:
        tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    else:
        raise ValueError(
            f"Feature array shape {arr.shape} does not match expected_channels={expected_channels} "
            "in either CHW or HWC layout."
        )

    if tensor.shape[-2] != image_size or tensor.shape[-1] != image_size:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    return tensor.contiguous()


def _to_chw_label_normalized(
    arr: np.ndarray,
    image_size: int = 256,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Convert raw DRC label ``.npy`` array to min-max normalized ``(1, H, W)`` tensor.

    Maps with zero maximum (no DRC violations) are explicitly returned as all-zeros.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
    elif arr.ndim == 3:
        if arr.shape[0] == 1:
            tensor = torch.from_numpy(np.ascontiguousarray(arr))
        elif arr.shape[-1] == 1:
            tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        else:
            raise ValueError(
                f"Expected single-channel label array, got shape {arr.shape}."
            )
    else:
        raise ValueError(f"Expected 2D or 3D label array, got shape {arr.shape}.")

    if tensor.shape[-2] != image_size or tensor.shape[-1] != image_size:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    y_max = float(tensor.max().item())
    if y_max <= 0.0:
        return torch.zeros_like(tensor)
    y_min = float(tensor.min().item())
    denom = (y_max - y_min) + eps
    return ((tensor - y_min) / denom).clamp(0.0, 1.0).contiguous()


@dataclass(frozen=True)
class SampleRecord:
    """Metadata for a matched ``(feature, label)`` DRC sample."""

    filename: str
    design_name: str
    feature_path: Path
    label_path: Path


@dataclass
class DesignSplit:
    """Disjoint Support (``d_s``), Validation (``d_v``), and Test/Query (``d_t``) splits."""

    design_name: str
    d_s: List[SampleRecord]
    d_v: List[SampleRecord]
    d_t: List[SampleRecord]

    def get_split(self, name: str) -> List[SampleRecord]:
        key = name.strip().lower()
        if key in ("d_s", "support"):
            return self.d_s
        if key in ("d_v", "val", "validation"):
            return self.d_v
        if key in ("d_t", "test", "query"):
            return self.d_t
        raise ValueError(f"Unknown split name={name!r}. Expected 'support'/'val'/'test'.")


class SplitQueryDataset(Dataset):
    """PyTorch Dataset wrapping a single split of ``SampleRecord`` items."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        image_size: int = 256,
        expected_channels: int = 4,
    ) -> None:
        self.records = list(records)
        self.image_size = int(image_size)
        self.expected_channels = int(expected_channels)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        rec = self.records[idx]
        feat = _to_chw_feature(
            np.load(rec.feature_path),
            expected_channels=self.expected_channels,
            image_size=self.image_size,
        )
        label = _to_chw_label_normalized(
            np.load(rec.label_path),
            image_size=self.image_size,
        )
        return feat, label, rec.filename


class CircuitNetDRCMetaDataset:
    """Manages per-design ``d_s / d_v / d_t`` splits and episodic sampling for URoute."""

    def __init__(
        self,
        data_root: str,
        design_names: Sequence[str],
        feature_subdir: str = "feature",
        label_subdir: str = "label",
        image_size: int = 256,
        expected_channels: int = 4,
        split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
        seed: int = 42,
        augmentation: Optional[GeometricAugmentation] = None,
        num_workers: int = 4,
        pin_memory: bool = True,
        min_support: int = 5,
    ) -> None:
        self.data_root = Path(data_root)
        self.feature_dir = self.data_root / feature_subdir
        self.label_dir = self.data_root / label_subdir
        self.image_size = int(image_size)
        self.expected_channels = int(expected_channels)
        self.split_ratios = tuple(float(r) for r in split_ratios)
        self.seed = int(seed)
        self.augmentation = augmentation
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.min_support = int(min_support)
        self.design_names: List[str] = list(design_names)

        if not self.design_names:
            raise ValueError("design_names must be a non-empty sequence.")
        if not self.feature_dir.is_dir():
            raise FileNotFoundError(f"Feature directory not found: {self.feature_dir}")
        if not self.label_dir.is_dir():
            raise FileNotFoundError(f"Label directory not found: {self.label_dir}")

        self.splits: Dict[str, DesignSplit] = self._build_splits()

    def _build_splits(self) -> Dict[str, DesignSplit]:
        grouped: Dict[str, List[SampleRecord]] = {d: [] for d in self.design_names}
        discovered_designs: set[str] = set()
        missing_labels = 0

        feature_files = sorted(
            f for f in os.listdir(self.feature_dir) if f.endswith(".npy")
        )
        for fname in feature_files:
            extracted = extract_design_name(fname)
            if extracted is not None:
                discovered_designs.add(extracted)

            matched_design = match_design_name(fname, self.design_names)
            if matched_design is None:
                continue

            feat_path = self.feature_dir / fname
            label_path = self.label_dir / fname
            if not label_path.is_file():
                missing_labels += 1
                logger.warning("Missing label file for feature %s; skipping.", fname)
                continue

            grouped[matched_design].append(
                SampleRecord(
                    filename=fname,
                    design_name=matched_design,
                    feature_path=feat_path,
                    label_path=label_path,
                )
            )

        if missing_labels > 0:
            logger.warning("Skipped %d feature file(s) without matching labels.", missing_labels)

        empty_designs = [d for d, recs in grouped.items() if len(recs) == 0]
        if empty_designs:
            raise ValueError(
                f"No matched .npy samples found for design(s): {empty_designs} "
                f"under '{self.feature_dir}'. Discovered designs on disk: "
                f"{sorted(discovered_designs)}"
            )

        splits: Dict[str, DesignSplit] = {}
        r_s, r_v, r_t = self.split_ratios
        for design_name in self.design_names:
            records = sorted(grouped[design_name], key=lambda r: r.filename)
            # Independent deterministic shuffle per design
            digest = hashlib.sha256(f"{self.seed}:{design_name}".encode("utf-8")).digest()
            design_seed = int.from_bytes(digest[:8], byteorder="big")
            rng = random.Random(design_seed)
            rng.shuffle(records)

            n_s, n_v, n_t = compute_split_sizes(
                len(records),
                support_ratio=r_s,
                val_ratio=r_v,
                test_ratio=r_t,
                min_support=self.min_support,
            )

            d_s = records[:n_s]
            d_v = records[n_s : n_s + n_v]
            d_t = records[n_s + n_v :]

            # Verify strict disjointness
            s_names = {r.filename for r in d_s}
            v_names = {r.filename for r in d_v}
            t_names = {r.filename for r in d_t}
            assert s_names.isdisjoint(v_names) and s_names.isdisjoint(t_names) and v_names.isdisjoint(t_names)

            splits[design_name] = DesignSplit(
                design_name=design_name,
                d_s=d_s,
                d_v=d_v,
                d_t=d_t,
            )
            logger.info(
                "Design '%s': total=%d -> d_s=%d, d_v=%d, d_t=%d.",
                design_name,
                len(records),
                len(d_s),
                len(d_v),
                len(d_t),
            )

        return splits

    def _load_pair(
        self,
        record: SampleRecord,
        augment: bool = False,
        rng: Optional[random.Random] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = _to_chw_feature(
            np.load(record.feature_path),
            expected_channels=self.expected_channels,
            image_size=self.image_size,
        )
        y = _to_chw_label_normalized(
            np.load(record.label_path),
            image_size=self.image_size,
        )
        if augment and self.augmentation is not None:
            x, y = self.augmentation(x, y, rng=rng)
        return x, y

    def build_support_tensor(
        self,
        design_name: str,
        indices: Sequence[int],
        augment: bool = False,
        rng: Optional[random.Random] = None,
    ) -> torch.Tensor:
        """Build support tensor of shape ``(1, N, C+1, H, W)`` from ``d_s`` indices."""
        d_s = self.splits[design_name].d_s
        shot_tensors: List[torch.Tensor] = []
        for idx in indices:
            x_s, y_s = self._load_pair(d_s[idx], augment=augment, rng=rng)
            shot_tensors.append(torch.cat([x_s, y_s], dim=0))
        return torch.stack(shot_tensors, dim=0).unsqueeze(0).contiguous()

    def sample_episode(
        self,
        design_name: str,
        num_shots: int = 5,
        num_queries: int = 1,
        query_split: str = "test",
        augment: bool = False,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, object]:
        """Sample a single meta-learning episode for ``design_name``.

        Applies geometric augmentation **independently** to each support sample
        and each query sample when ``augment=True``.
        """
        gen = rng if rng is not None else random
        design_split = self.splits[design_name]
        support_pool = design_split.d_s
        query_pool = design_split.get_split(query_split)

        if len(support_pool) >= num_shots:
            support_records = gen.sample(support_pool, k=num_shots)
        else:
            logger.warning(
                "Design '%s' has |d_s|=%d < requested num_shots=%d; sampling with replacement.",
                design_name,
                len(support_pool),
                num_shots,
            )
            support_records = [gen.choice(support_pool) for _ in range(num_shots)]

        if len(query_pool) >= num_queries:
            query_records = gen.sample(query_pool, k=num_queries)
        else:
            query_records = [gen.choice(query_pool) for _ in range(num_queries)]

        # Independent augmentation on support set
        support_list: List[torch.Tensor] = []
        for rec in support_records:
            x_s, y_s = self._load_pair(rec, augment=augment, rng=gen)
            support_list.append(torch.cat([x_s, y_s], dim=0))
        support = torch.stack(support_list, dim=0).unsqueeze(0).contiguous()  # (1, N, 5, H, W)

        # Independent augmentation on query set
        qx_list: List[torch.Tensor] = []
        qy_list: List[torch.Tensor] = []
        q_names: List[str] = []
        for rec in query_records:
            x_q, y_q = self._load_pair(rec, augment=augment, rng=gen)
            qx_list.append(x_q)
            qy_list.append(y_q)
            q_names.append(rec.filename)
        query_x = torch.stack(qx_list, dim=0).contiguous()  # (Q, 4, H, W)
        query_y = torch.stack(qy_list, dim=0).contiguous()  # (Q, 1, H, W)

        return {
            "query_x": query_x,
            "query_y": query_y,
            "support": support,
            "design_name": design_name,
            "query_filenames": q_names,
        }

    def get_split_dataloader(
        self,
        design_name: str,
        split: str = "val",
        batch_size: int = 4,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None,
    ) -> DataLoader:
        """Create a deterministic ``DataLoader`` over ``d_s``, ``d_v``, or ``d_t``."""
        records = self.splits[design_name].get_split(split)
        dataset = SplitQueryDataset(
            records=records,
            image_size=self.image_size,
            expected_channels=self.expected_channels,
        )
        nw = self.num_workers if num_workers is None else int(num_workers)
        pm = (self.pin_memory if pin_memory is None else bool(pin_memory)) and torch.cuda.is_available()
        return DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=nw,
            pin_memory=pm,
            drop_last=False,
        )
