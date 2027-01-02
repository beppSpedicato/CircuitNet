"""Flat PyTorch Dataset for standard full-test-set RouteNet evaluation."""

from __future__ import annotations

import logging
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

logger = logging.getLogger(__name__)

_N28_DESIGN_RE = re.compile(r"^\d{1,5}-(?P<design>.+?)-\d(?:-|$)")
_N28_PREFIX_RE = re.compile(r"^\d{1,5}-")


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
    """Match a filename to one of ``target_designs`` via exact case-insensitive name match.

    Extracts the design identifier using ``extract_design_name`` (N14 ``<design>_...``
    or N28 ``<id>-<design>-<macro_count>-...``) and requires an exact case-insensitive
    match against ``target_designs``. This guarantees N14 base designs (``RISCY``,
    ``RISCY-FPU``, ``zero-riscy``) never match N28 ``-a``/``-b`` variants (or vice
    versa) unless those variants are explicitly requested in ``target_designs``.

    If ``extract_design_name`` returns ``None`` (non-standard filename without ``_``
    or the N28 numeric-macro pattern), falls back only to an exact case-insensitive
    stem match (never prefix matching across ``-``).
    """
    lookup = {d.lower(): d for d in target_designs}
    extracted = extract_design_name(file_path)
    if extracted is not None:
        return lookup.get(extracted.lower())

    stem = os.path.splitext(os.path.basename(file_path))[0].lower()
    if stem in lookup:
        return lookup[stem]
    stripped = _N28_PREFIX_RE.sub("", stem)
    if stripped != stem and stripped in lookup:
        return lookup[stripped]
    return None


def _to_chw_feature(
    arr: np.ndarray,
    expected_channels: int = 9,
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


def _to_chw_label(
    arr: np.ndarray,
    image_size: int = 256,
    normalize_label: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Convert raw DRC label ``.npy`` array to ``(1, H, W)`` ``float32`` tensor.

    When ``normalize_label=False`` (default), returns the raw preprocessed label
    as used in ``drc_prediction/datasets/drc_dataset.py`` (typically ``DRC/200``).
    When ``normalize_label=True``, applies URoute's per-map min-max normalization.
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

    if not normalize_label:
        return tensor.contiguous()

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


class CircuitNetDRCTestDataset(Dataset):
    """Flat PyTorch Dataset covering the entire test set in a single pass.

    Supports two discovery modes:
    - **CSV mode** (``ann_file`` provided): reads ``feature_rel,label_rel`` pairs
      from the annotation CSV (matching ``drc_prediction/files/test_merged.csv``).
    - **Directory mode** (``ann_file`` is ``None``): scans
      ``<data_root>/<feature_subdir>/*.npy`` paired with ``<label_subdir>/*.npy``.
      If ``design_names`` is non-empty, filters case-insensitively by design;
      if ``design_names`` is ``None`` or empty, includes all matched pairs.
    """

    def __init__(
        self,
        data_root: str,
        ann_file: Optional[str] = None,
        design_names: Optional[Sequence[str]] = None,
        feature_subdir: str = "feature",
        label_subdir: str = "label",
        image_size: int = 256,
        expected_channels: int = 9,
        normalize_label: bool = False,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.ann_file = Path(ann_file) if ann_file is not None else None
        self.design_names: Optional[List[str]] = (
            [str(d) for d in design_names] if design_names else None
        )
        self.feature_dir = self.data_root / feature_subdir
        self.label_dir = self.data_root / label_subdir
        self.image_size = int(image_size)
        self.expected_channels = int(expected_channels)
        self.normalize_label = bool(normalize_label)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)

        self.records: List[SampleRecord] = self._discover_records()

    def _discover_from_ann_file(self) -> List[SampleRecord]:
        assert self.ann_file is not None
        if not self.ann_file.is_file():
            raise FileNotFoundError(f"Annotation CSV file not found: {self.ann_file}")

        records: List[SampleRecord] = []
        missing_files = 0
        with self.ann_file.open("r", encoding="utf-8") as fin:
            for line_num, raw_line in enumerate(fin, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2:
                    raise ValueError(
                        f"Invalid line {line_num} in {self.ann_file}: {raw_line!r}. "
                        "Expected 'feature_path,label_path'."
                    )
                feat_rel, label_rel = parts[0], parts[1]
                feat_path = Path(feat_rel) if os.path.isabs(feat_rel) else self.data_root / feat_rel
                label_path = Path(label_rel) if os.path.isabs(label_rel) else self.data_root / label_rel

                if not feat_path.is_file() or not label_path.is_file():
                    missing_files += 1
                    logger.warning(
                        "Missing file(s) for CSV entry %s (feat_exists=%s, label_exists=%s); skipping.",
                        feat_rel,
                        feat_path.is_file(),
                        label_path.is_file(),
                    )
                    continue

                fname = feat_path.name
                design = extract_design_name(fname) or "unknown"
                records.append(
                    SampleRecord(
                        filename=fname,
                        design_name=design,
                        feature_path=feat_path,
                        label_path=label_path,
                    )
                )

        if missing_files > 0:
            logger.warning(
                "Skipped %d CSV entry/entries with missing feature or label files.",
                missing_files,
            )
        if not records:
            raise ValueError(
                f"No valid (feature, label) sample pairs loaded from '{self.ann_file}' "
                f"with data_root='{self.data_root}'."
            )
        return records

    def _discover_from_directory(self) -> List[SampleRecord]:
        if not self.feature_dir.is_dir():
            raise FileNotFoundError(f"Feature directory not found: {self.feature_dir}")
        if not self.label_dir.is_dir():
            raise FileNotFoundError(f"Label directory not found: {self.label_dir}")

        records: List[SampleRecord] = []
        discovered_designs: set[str] = set()
        design_counts: Counter[str] = Counter()
        missing_labels = 0

        feature_files = sorted(
            f for f in os.listdir(self.feature_dir) if f.endswith(".npy")
        )
        for fname in feature_files:
            extracted = extract_design_name(fname)
            if extracted is not None:
                discovered_designs.add(extracted)

            if self.design_names is not None:
                matched_design = match_design_name(fname, self.design_names)
                if matched_design is None:
                    continue
            else:
                matched_design = extracted or "unknown"

            feat_path = self.feature_dir / fname
            label_path = self.label_dir / fname
            if not label_path.is_file():
                missing_labels += 1
                logger.warning("Missing label file for feature %s; skipping.", fname)
                continue

            records.append(
                SampleRecord(
                    filename=fname,
                    design_name=matched_design,
                    feature_path=feat_path,
                    label_path=label_path,
                )
            )
            design_counts[matched_design] += 1

        if missing_labels > 0:
            logger.warning(
                "Skipped %d feature file(s) without matching labels.", missing_labels
            )

        if self.design_names is not None:
            empty_designs = [d for d in self.design_names if design_counts[d] == 0]
            if empty_designs:
                raise ValueError(
                    f"No matched .npy samples found for design(s): {empty_designs} "
                    f"under '{self.feature_dir}'. Discovered designs on disk: "
                    f"{sorted(discovered_designs)}"
                )

        if not records:
            raise ValueError(
                f"No valid (feature, label) .npy pairs found under '{self.feature_dir}'."
            )
        return records

    def _discover_records(self) -> List[SampleRecord]:
        if self.ann_file is not None:
            records = self._discover_from_ann_file()
            source_desc = f"ann_file={self.ann_file}"
        else:
            records = self._discover_from_directory()
            if self.design_names is not None:
                source_desc = f"directory filter test_designs={self.design_names}"
            else:
                source_desc = f"full directory {self.feature_dir}"

        counts = Counter(r.design_name for r in records)
        breakdown = ", ".join(f"{d}={counts[d]}" for d in sorted(counts))
        logger.info(
            "Loaded %d total test sample(s) from %s (normalize_label=%s) [%s].",
            len(records),
            source_desc,
            self.normalize_label,
            breakdown,
        )
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        rec = self.records[idx]
        feat = _to_chw_feature(
            np.load(rec.feature_path),
            expected_channels=self.expected_channels,
            image_size=self.image_size,
        )
        label = _to_chw_label(
            np.load(rec.label_path),
            image_size=self.image_size,
            normalize_label=self.normalize_label,
        )
        return feat, label, rec.filename

    def get_design_names(self) -> List[str]:
        """Return sorted list of distinct design identities present in ``self.records``."""
        return sorted({rec.design_name for rec in self.records})

    def get_design_indices(self) -> Dict[str, List[int]]:
        """Map each distinct design identity (sorted) to its dataset indices in record order."""
        groups: Dict[str, List[int]] = {}
        for idx, rec in enumerate(self.records):
            groups.setdefault(rec.design_name, []).append(idx)
        return {design: groups[design] for design in sorted(groups.keys())}

    def get_dataloader(
        self,
        batch_size: int = 8,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None,
    ) -> DataLoader:
        """Create a deterministic ``DataLoader`` over the full test set."""
        nw = self.num_workers if num_workers is None else int(num_workers)
        pm = (
            self.pin_memory if pin_memory is None else bool(pin_memory)
        ) and torch.cuda.is_available()
        return DataLoader(
            self,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=nw,
            pin_memory=pm,
            drop_last=False,
        )

    def get_subset_dataloader(
        self,
        indices: Sequence[int],
        batch_size: int = 8,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None,
    ) -> DataLoader:
        """Create a deterministic ``DataLoader`` over a subset of dataset indices."""
        nw = self.num_workers if num_workers is None else int(num_workers)
        pm = (
            self.pin_memory if pin_memory is None else bool(pin_memory)
        ) and torch.cuda.is_available()
        subset = Subset(self, [int(i) for i in indices])
        return DataLoader(
            subset,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=nw,
            pin_memory=pm,
            drop_last=False,
        )
