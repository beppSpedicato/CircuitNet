"""Datasets and fast-fail 4-channel tensor loader for URoute."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os.path as osp
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.augmentations import JointRoutabilityAugment
from datasets.design_parser import extract_design_name

Pair = Tuple[str, str]
EpisodeSpec = Tuple[int, int, List[int]]


def validate_channel_config(
    in_channels: int, feature_channels: Optional[Sequence[int]] = None
) -> Optional[List[int]]:
    """Validate ``in_channels`` against optional ``feature_channels`` indices."""
    in_channels = int(in_channels)
    if in_channels < 1:
        raise ValueError(f"in_channels must be >= 1, got {in_channels}")
    if feature_channels is None:
        return None
    channels = [int(c) for c in feature_channels]
    if not channels:
        raise ValueError("feature_channels must be null or a non-empty list of ints")
    if len(channels) != in_channels:
        raise ValueError(
            f"Channel config mismatch: in_channels={in_channels} != "
            f"len(feature_channels)={len(channels)} ({channels})"
        )
    if any(c < 0 for c in channels):
        raise ValueError(f"Negative channel index in feature_channels={channels}")
    return channels


def load_pair(
    feature_path: str,
    label_path: str,
    in_channels: int = 4,
    feature_channels: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load an HWC feature/label pair and return CHW ``float32`` arrays.

    Expected shapes on disk:
      - ``feature``: ``(H, W, C)`` (default ``C=4`` URoute features)
      - ``label``:   ``(H, W, 1)`` or 2D ``(H, W)`` (unsqueezed to ``(H, W, 1)``)

    Raises:
        ValueError: On unexpected ndim, channel count, or spatial mismatch.
    """
    feat = np.load(feature_path)
    lab = np.load(label_path)

    if feat.ndim != 3:
        raise ValueError(
            f"Expected 3D HWC feature array at {feature_path!r}, got shape {feat.shape}"
        )
    if lab.ndim == 2:
        lab = lab[..., None]
    elif lab.ndim != 3:
        raise ValueError(
            f"Expected 2D or 3D label array at {label_path!r}, got shape {lab.shape}"
        )

    if feature_channels is not None:
        max_idx = max(feature_channels)
        if max_idx >= feat.shape[2]:
            raise ValueError(
                f"feature_channels={list(feature_channels)} out of bounds for "
                f"{feature_path!r} with shape {feat.shape}"
            )
        feat = feat[:, :, list(feature_channels)]

    feat_chw = np.ascontiguousarray(feat.transpose(2, 0, 1), dtype=np.float32)
    lab_chw = np.ascontiguousarray(lab.transpose(2, 0, 1), dtype=np.float32)

    if feat_chw.shape[0] != in_channels:
        raise ValueError(
            f"Feature channel mismatch at {feature_path!r}: expected C={in_channels} "
            f"(HWC on disk), got shape {feat.shape} -> CHW {feat_chw.shape}. "
            f"Verify files are stored as (H, W, {in_channels}) and not ({in_channels}, H, W)."
        )
    if lab_chw.shape[0] != 1:
        raise ValueError(
            f"Expected single-channel DRC label at {label_path!r}, got CHW {lab_chw.shape}"
        )
    if feat_chw.shape[1:] != lab_chw.shape[1:]:
        raise ValueError(
            f"Spatial shape mismatch between {feature_path!r} {feat_chw.shape} "
            f"and {label_path!r} {lab_chw.shape}"
        )

    return feat_chw, lab_chw


def _index_csv_by_task(
    ann_file: str,
    dataroot: Optional[str] = None,
    design_name_target: Optional[str] = None,
) -> Dict[str, List[Pair]]:
    grouped: Dict[str, List[Pair]] = defaultdict(list)
    available_designs = set()

    with open(ann_file, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            feat_rel, lab_rel = (p.strip() for p in line.split(",", 1))
            design = extract_design_name(lab_rel)
            available_designs.add(design)
            if design_name_target is not None and design != design_name_target:
                continue
            feat_path = osp.join(dataroot, feat_rel) if dataroot else feat_rel
            lab_path = osp.join(dataroot, lab_rel) if dataroot else lab_rel
            grouped[design].append((feat_path, lab_path))

    if design_name_target is not None and not grouped:
        raise ValueError(
            f"No samples matched design_name_target={design_name_target!r} "
            f"in {ann_file!r}. Available designs: {sorted(available_designs)}"
        )
    if not grouped:
        raise ValueError(f"No samples loaded from {ann_file!r}")
    return dict(grouped)


def _deterministic_seed(*parts: object) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], byteorder="big")


class URouteEpisodeDataset:
    """Episode loader for meta-training (supports main-process sampling).

    Sampling ``(task_idx, query_idx, support_indices)`` exclusively in the main
    process prevents stale ``TaskImportanceSampler`` probabilities across workers.
    Disk I/O is parallelized safely with a ``ThreadPoolExecutor``.
    """

    def __init__(
        self,
        support_ann_file: str,
        query_ann_file: str,
        dataroot: Optional[str] = None,
        in_channels: int = 4,
        feature_channels: Optional[Sequence[int]] = None,
        num_shots: int = 5,
        augment: Optional[JointRoutabilityAugment] = None,
    ) -> None:
        self.feature_channels = validate_channel_config(in_channels, feature_channels)
        self.in_channels = int(in_channels)
        self.num_shots = int(num_shots)
        self.augment = augment

        support_raw = _index_csv_by_task(support_ann_file, dataroot)
        query_raw = _index_csv_by_task(query_ann_file, dataroot)

        common_tasks = sorted(set(support_raw.keys()) & set(query_raw.keys()))
        if not common_tasks:
            raise ValueError(
                f"No overlapping tasks between support ({support_ann_file!r}) "
                f"and query ({query_ann_file!r})."
            )

        missing_in_q = sorted(set(support_raw.keys()) - set(query_raw.keys()))
        missing_in_s = sorted(set(query_raw.keys()) - set(support_raw.keys()))
        if missing_in_q or missing_in_s:
            raise ValueError(
                f"Task mismatch between support and query CSVs: "
                f"missing_in_query={missing_in_q}, missing_in_support={missing_in_s}"
            )

        self.task_names: List[str] = common_tasks
        self.support_by_task: Dict[str, List[Pair]] = {
            t: support_raw[t] for t in common_tasks
        }
        self.query_by_task: Dict[str, List[Pair]] = {
            t: query_raw[t] for t in common_tasks
        }

        for t in self.task_names:
            n_s = len(self.support_by_task[t])
            n_q = len(self.query_by_task[t])
            if n_s < self.num_shots:
                raise ValueError(
                    f"Task {t!r} has only {n_s} support samples (< num_shots={self.num_shots})"
                )
            if n_q < 1:
                raise ValueError(f"Task {t!r} has no query samples")
            overlap = set(self.support_by_task[t]) & set(self.query_by_task[t])
            if overlap:
                raise ValueError(
                    f"Found {len(overlap)} overlapping support/query samples in task {t!r}"
                )

    def sample_episode_spec(
        self, task_idx: int, rng: random.Random, num_shots: Optional[int] = None
    ) -> EpisodeSpec:
        """Draw a single (task_idx, query_idx, support_indices) episode spec."""
        k = self.num_shots if num_shots is None else int(num_shots)
        task_name = self.task_names[task_idx]
        n_q = len(self.query_by_task[task_name])
        n_s = len(self.support_by_task[task_name])
        if k > n_s:
            raise ValueError(
                f"Requested num_shots={k} > support pool size {n_s} for task {task_name!r}"
            )
        query_idx = rng.randrange(n_q)
        support_indices = rng.sample(range(n_s), k)
        return task_idx, query_idx, support_indices

    def load_episode(self, spec: EpisodeSpec, aug_seed: int) -> dict:
        """Load and independently augment one episode."""
        task_idx, query_idx, support_indices = spec
        task_name = self.task_names[task_idx]
        q_feat_path, q_lab_path = self.query_by_task[task_name][query_idx]

        qx, qy = load_pair(
            q_feat_path,
            q_lab_path,
            in_channels=self.in_channels,
            feature_channels=self.feature_channels,
        )
        if self.augment is not None and self.augment.enabled:
            q_rng = np.random.default_rng(_deterministic_seed(aug_seed, "q"))
            qx, qy = self.augment(qx, qy, rng=q_rng)

        sx_list: List[np.ndarray] = []
        sy_list: List[np.ndarray] = []
        for s_pos, s_idx in enumerate(support_indices):
            s_feat_path, s_lab_path = self.support_by_task[task_name][s_idx]
            sx, sy = load_pair(
                s_feat_path,
                s_lab_path,
                in_channels=self.in_channels,
                feature_channels=self.feature_channels,
            )
            if self.augment is not None and self.augment.enabled:
                s_rng = np.random.default_rng(_deterministic_seed(aug_seed, "s", s_pos))
                sx, sy = self.augment(sx, sy, rng=s_rng)
            sx_list.append(sx)
            sy_list.append(sy)

        return {
            "query_x": qx,
            "query_y": qy,
            "support_x": np.stack(sx_list, axis=0),
            "support_y": np.stack(sy_list, axis=0),
            "task_idx": task_idx,
            "task_name": task_name,
            "label_path": q_lab_path,
        }

    def load_batch(
        self,
        specs: Sequence[EpisodeSpec],
        rng: random.Random,
        executor: Optional[ThreadPoolExecutor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        """Load a batch of episode specs and collate into PyTorch tensors."""
        aug_seeds = [rng.getrandbits(63) for _ in specs]
        if executor is not None and len(specs) > 1:
            futures = [
                executor.submit(self.load_episode, spec, seed)
                for spec, seed in zip(specs, aug_seeds)
            ]
            episodes = [f.result() for f in futures]
        else:
            episodes = [
                self.load_episode(spec, seed) for spec, seed in zip(specs, aug_seeds)
            ]

        query_x = torch.from_numpy(np.stack([e["query_x"] for e in episodes], axis=0))
        query_y = torch.from_numpy(np.stack([e["query_y"] for e in episodes], axis=0))
        support_x = torch.from_numpy(np.stack([e["support_x"] for e in episodes], axis=0))
        support_y = torch.from_numpy(np.stack([e["support_y"] for e in episodes], axis=0))
        task_indices = [int(e["task_idx"]) for e in episodes]
        return query_x, query_y, support_x, support_y, task_indices


class URouteEvalDataset(Dataset):
    """Deterministic few-shot dataset for validation (d_v) and testing (d_t)."""

    def __init__(
        self,
        support_ann_file: str,
        query_ann_file: str,
        dataroot: Optional[str] = None,
        in_channels: int = 4,
        feature_channels: Optional[Sequence[int]] = None,
        num_shots: int = 5,
        support_mode: str = "per_query",
        support_split_id: int = 0,
        seed: int = 42,
        design_name_target: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        if support_mode not in ("per_query", "fixed_subset"):
            raise ValueError(
                f"support_mode must be 'per_query' or 'fixed_subset', got {support_mode!r}"
            )
        if support_split_id < 0:
            raise ValueError(f"support_split_id must be >= 0, got {support_split_id}")

        self.feature_channels = validate_channel_config(in_channels, feature_channels)
        self.in_channels = int(in_channels)
        self.num_shots = int(num_shots)
        self.support_mode = support_mode
        self.support_split_id = int(support_split_id)
        self.seed = int(seed)
        self.design_name_target = design_name_target

        support_by_task = _index_csv_by_task(
            support_ann_file, dataroot, design_name_target=design_name_target
        )
        query_by_task = _index_csv_by_task(
            query_ann_file, dataroot, design_name_target=design_name_target
        )

        self.task_names: List[str] = sorted(query_by_task.keys())
        self.support_by_task: Dict[str, List[Pair]] = {}
        self.fixed_support_indices: Dict[str, List[int]] = {}

        for task in self.task_names:
            if task not in support_by_task:
                raise ValueError(
                    f"Task {task!r} present in query CSV ({query_ann_file!r}) "
                    f"but missing from support CSV ({support_ann_file!r})."
                )
            s_list = support_by_task[task]
            self.support_by_task[task] = s_list

            # Verify zero leakage between support and query sets
            overlap = set(s_list) & set(query_by_task[task])
            if overlap:
                raise ValueError(
                    f"Found {len(overlap)} overlapping support/query samples in task {task!r}"
                )

            if self.support_mode == "per_query":
                if len(s_list) < self.num_shots:
                    raise ValueError(
                        f"Task {task!r} has only {len(s_list)} support samples "
                        f"(< num_shots={self.num_shots})"
                    )
            else:
                start = self.support_split_id * self.num_shots
                end = start + self.num_shots
                if end > len(s_list):
                    raise ValueError(
                        f"Task {task!r} has only {len(s_list)} support samples; "
                        f"cannot slice fixed_subset [{start}:{end}] "
                        f"(support_split_id={self.support_split_id}, num_shots={self.num_shots})"
                    )
                order = list(range(len(s_list)))
                rng = random.Random(_deterministic_seed(self.seed, "fixed", task))
                rng.shuffle(order)
                self.fixed_support_indices[task] = order[start:end]

        # Build flat query list (optionally stratified-capped for fast mid-run val)
        if max_samples is not None and max_samples > 0:
            total_q = sum(len(query_by_task[t]) for t in self.task_names)
            if max_samples < total_q:
                selected: List[Tuple[str, str, str]] = []
                # Allocate proportionally with at least 1 sample per task when possible
                per_task: Dict[str, List[Pair]] = {}
                for task in self.task_names:
                    items = list(query_by_task[task])
                    rng = random.Random(_deterministic_seed(self.seed, "valcap", task))
                    rng.shuffle(items)
                    quota = max(1, int(round(max_samples * len(items) / total_q)))
                    per_task[task] = items[: min(quota, len(items))]
                for task in self.task_names:
                    for fp, lp in per_task[task]:
                        selected.append((task, fp, lp))
                # Trim gently if rounding pushed slightly over max_samples
                if len(selected) > max_samples:
                    rng = random.Random(self.seed)
                    rng.shuffle(selected)
                    selected = selected[:max_samples]
                    selected.sort(key=lambda x: (x[0], x[2]))
                self.samples = selected
            else:
                self.samples = [
                    (t, fp, lp)
                    for t in self.task_names
                    for fp, lp in query_by_task[t]
                ]
        else:
            self.samples = [
                (t, fp, lp) for t in self.task_names for fp, lp in query_by_task[t]
            ]

    def _select_support_indices(self, task: str, query_label_path: str) -> List[int]:
        if self.support_mode == "fixed_subset":
            return self.fixed_support_indices[task]
        n_s = len(self.support_by_task[task])
        stem = osp.splitext(osp.basename(query_label_path))[0]
        rng = random.Random(
            _deterministic_seed(self.seed, self.support_split_id, task, stem)
        )
        return rng.sample(range(n_s), self.num_shots)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        task, q_feat_path, q_lab_path = self.samples[idx]
        qx, qy = load_pair(
            q_feat_path,
            q_lab_path,
            in_channels=self.in_channels,
            feature_channels=self.feature_channels,
        )

        s_indices = self._select_support_indices(task, q_lab_path)
        sx_list: List[np.ndarray] = []
        sy_list: List[np.ndarray] = []
        for s_idx in s_indices:
            s_feat_path, s_lab_path = self.support_by_task[task][s_idx]
            sx, sy = load_pair(
                s_feat_path,
                s_lab_path,
                in_channels=self.in_channels,
                feature_channels=self.feature_channels,
            )
            sx_list.append(sx)
            sy_list.append(sy)

        support_x = np.stack(sx_list, axis=0)
        support_y = np.stack(sy_list, axis=0)
        return qx, qy, support_x, support_y, q_lab_path, task
