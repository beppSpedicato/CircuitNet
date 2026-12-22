# Copyright 2022 CircuitNet. All rights reserved.
# Episodic few-shot dataset and Algorithm 1 importance sampler for URouteNet.

from __future__ import annotations

from collections import defaultdict, deque
import os.path as osp
import random
from typing import Iterator
import warnings

import numpy as np
from torch.utils.data import Dataset, Sampler

from .drc_dataset import (
    extract_design_name,
    extract_task_key,
    load_feature_label_pair,
)


def _load_csv_entries(
    ann_file: str,
    dataroot: str | None = None,
    design_name_target: str | None = None,
) -> tuple[list[dict], set[str]]:
    entries: list[dict] = []
    available_designs: set[str] = set()
    with open(ann_file, "r") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            feature, label = line.split(",")
            if design_name_target is not None:
                design_name = extract_design_name(label)
                if design_name is not None:
                    available_designs.add(design_name)
                if design_name != design_name_target:
                    continue
            feature_path = osp.join(dataroot, feature) if dataroot is not None else feature
            label_path = osp.join(dataroot, label) if dataroot is not None else label
            entries.append(
                {
                    "feature_path": feature_path,
                    "label_path": label_path,
                    "task_key": extract_task_key(label),
                }
            )
    if design_name_target is not None and len(entries) == 0:
        raise ValueError(
            f"No samples matched design_name_target={design_name_target!r} "
            f"in '{ann_file}'. Available designs: {sorted(available_designs)}"
        )
    return entries, available_designs


def _group_entries_by_task(
    entries: list[dict],
) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in entries:
        grouped[item["task_key"]].append(item)
    return {
        k: sorted(v, key=lambda d: d["label_path"])
        for k, v in sorted(grouped.items())
    }


def _translate_zero_pad(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    if dy == 0 and dx == 0:
        return arr
    _, h, w = arr.shape
    out = np.zeros_like(arr)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[:, dst_y0:dst_y1, dst_x0:dst_x1] = arr[:, src_y0:src_y1, src_x0:src_x1]
    return out


def augment_pair(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    max_translate_frac: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply aligned spatial augmentations (rot90, H/V flip, zero-pad translate).

    Args:
        x: Feature tensor ``(C, H, W)``.
        y: Label tensor ``(1, H, W)``.
        rng: NumPy random generator.
        max_translate_frac: Max translation as fraction of ``H`` / ``W``.
    """
    k = int(rng.integers(0, 4))
    if k != 0:
        x = np.rot90(x, k=k, axes=(1, 2))
        y = np.rot90(y, k=k, axes=(1, 2))

    if rng.random() < 0.5:
        x = x[:, :, ::-1]
        y = y[:, :, ::-1]

    if rng.random() < 0.5:
        x = x[:, ::-1, :]
        y = y[:, ::-1, :]

    if max_translate_frac > 0.0:
        _, h, w = x.shape
        max_dy = int(round(h * max_translate_frac))
        max_dx = int(round(w * max_translate_frac))
        dy = int(rng.integers(-max_dy, max_dy + 1)) if max_dy > 0 else 0
        dx = int(rng.integers(-max_dx, max_dx + 1)) if max_dx > 0 else 0
        x = _translate_zero_pad(x, dy, dx)
        y = _translate_zero_pad(y, dy, dx)

    return (
        np.ascontiguousarray(x, dtype=np.float32),
        np.ascontiguousarray(y, dtype=np.float32),
    )


class TaskImportanceSampler:
    """Importance sampling over training tasks (URoute Algorithm 1)."""

    def __init__(
        self,
        task_keys: list[tuple[str, str]],
        buffer_size: int = 10,
        gamma: float = 0.01,
        seed: int = 42,
        enabled: bool = True,
    ):
        if len(task_keys) == 0:
            raise ValueError("TaskImportanceSampler requires at least one task.")
        self.task_keys = list(task_keys)
        self.n_tasks = len(self.task_keys)
        self.buffer_size = int(buffer_size)
        self.gamma = float(gamma)
        self.enabled = bool(enabled)
        self.rng = np.random.default_rng(seed)
        self.history: list[deque[float]] = [
            deque(maxlen=self.buffer_size) for _ in range(self.n_tasks)
        ]
        self.probs = np.full(self.n_tasks, 1.0 / self.n_tasks, dtype=np.float64)

    def sample_task(self) -> tuple[int, float]:
        if not self.enabled or self.n_tasks == 1:
            idx = int(self.rng.integers(0, self.n_tasks))
            return idx, 1.0 / self.n_tasks
        idx = int(self.rng.choice(self.n_tasks, p=self.probs))
        return idx, float(self.probs[idx])

    def update(self, task_idx: int, loss_value: float) -> None:
        if not self.enabled or self.n_tasks == 1:
            return
        if not np.isfinite(loss_value):
            return
        self.history[task_idx].append(max(float(loss_value), 0.0))

        observed = [float(np.mean(h)) for h in self.history if len(h) > 0]
        if not observed:
            return
        fallback_mean = float(np.mean(observed))
        means = np.array(
            [float(np.mean(h)) if len(h) > 0 else fallback_mean for h in self.history],
            dtype=np.float64,
        )
        total = float(means.sum())
        if total <= 0.0:
            q = np.full(self.n_tasks, 1.0 / self.n_tasks, dtype=np.float64)
        else:
            q = means / total

        self.probs = (1.0 - self.gamma) * q + (self.gamma / self.n_tasks)
        self.probs /= self.probs.sum()

    def get_probs_dict(self) -> dict[str, float]:
        return {
            f"{tech}/{design}": float(p)
            for (tech, design), p in zip(self.task_keys, self.probs)
        }


class URouteImportanceBatchSampler(Sampler[list[tuple]]):
    """Main-process batch sampler drawing episodic specs from live task probabilities."""

    def __init__(
        self,
        importance_sampler: TaskImportanceSampler,
        task_sizes: list[int],
        n_shots: int = 5,
        batch_size: int = 4,
        seed: int = 42,
    ):
        super().__init__()
        self.importance_sampler = importance_sampler
        self.task_sizes = list(task_sizes)
        self.n_shots = int(n_shots)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)
        self._length = max(1, sum(self.task_sizes) // self.batch_size)

    def _sample_episode(self) -> tuple[int, int, tuple[int, ...], float, int]:
        task_idx, p_sampled = self.importance_sampler.sample_task()
        size = self.task_sizes[task_idx]
        query_local_idx = int(self.rng.integers(0, size))

        if size == 1:
            support_indices = (query_local_idx,) * self.n_shots
        else:
            candidates = np.empty(size - 1, dtype=np.int64)
            candidates[:query_local_idx] = np.arange(0, query_local_idx, dtype=np.int64)
            candidates[query_local_idx:] = np.arange(query_local_idx + 1, size, dtype=np.int64)
            replace = len(candidates) < self.n_shots
            chosen = self.rng.choice(candidates, size=self.n_shots, replace=replace)
            support_indices = tuple(int(i) for i in chosen)

        ep_seed = int(self.rng.integers(0, 2**31 - 1))
        return (task_idx, query_local_idx, support_indices, float(p_sampled), ep_seed)

    def __iter__(self) -> Iterator[list[tuple]]:
        while True:
            yield [self._sample_episode() for _ in range(self.batch_size)]

    def __len__(self) -> int:
        return self._length


class URouteTrainDataset(Dataset):
    """Episodic few-shot training dataset indexed by main-process episode specs."""

    def __init__(
        self,
        ann_file: str,
        dataroot: str | None = None,
        n_shots: int = 5,
        augment: bool = True,
        max_translate_frac: float = 0.1,
        design_name_target: str | None = None,
        **kwargs,
    ):
        super().__init__()
        self.ann_file = ann_file
        self.dataroot = dataroot
        self.n_shots = int(n_shots)
        self.augment = bool(augment)
        self.max_translate_frac = float(max_translate_frac)
        self.design_name_target = design_name_target

        entries, _ = _load_csv_entries(
            ann_file, dataroot=dataroot, design_name_target=design_name_target
        )
        if len(entries) == 0:
            raise ValueError(f"No samples found in '{ann_file}'.")

        self.task_to_samples = _group_entries_by_task(entries)
        self.task_keys = list(self.task_to_samples.keys())
        self.task_lists = [self.task_to_samples[k] for k in self.task_keys]
        self.task_sizes = [len(v) for v in self.task_lists]
        self.num_tasks = len(self.task_keys)

        for k, samples in self.task_to_samples.items():
            if len(samples) <= self.n_shots:
                warnings.warn(
                    f"Training task {k} has {len(samples)} sample(s) (<= n_shots={self.n_shots}); "
                    "support shots will be sampled with replacement."
                )

    def __len__(self) -> int:
        return sum(self.task_sizes)

    def __getitem__(self, spec: tuple[int, int, tuple[int, ...], float, int]):
        task_idx, query_local_idx, support_local_indices, p_sampled, ep_seed = spec
        samples = self.task_lists[task_idx]
        q_item = samples[query_local_idx]
        qx, qy = load_feature_label_pair(q_item["feature_path"], q_item["label_path"])

        rng = np.random.default_rng(ep_seed) if self.augment else None
        if rng is not None:
            qx, qy = augment_pair(qx, qy, rng, self.max_translate_frac)

        sx_list = []
        sy_list = []
        for s_idx in support_local_indices:
            s_item = samples[s_idx]
            sx, sy = load_feature_label_pair(s_item["feature_path"], s_item["label_path"])
            if rng is not None:
                sx, sy = augment_pair(sx, sy, rng, self.max_translate_frac)
            sx_list.append(sx)
            sy_list.append(sy)

        support_x = np.stack(sx_list, axis=0)
        support_y = np.stack(sy_list, axis=0)
        return (
            qx,
            qy,
            support_x,
            support_y,
            int(task_idx),
            np.float32(p_sampled),
            q_item["label_path"],
        )


def _deterministic_task_order(
    pool: list[dict], task_key: tuple[str, str], seed: int
) -> list[dict]:
    ordered = sorted(pool, key=lambda d: d["label_path"])
    task_rng = random.Random(f"{seed}:{task_key[0]}:{task_key[1]}")
    task_rng.shuffle(ordered)
    return ordered


class URouteEvalDataset(Dataset):
    """Deterministic, non-augmented few-shot dataset for validation and testing."""

    def __init__(
        self,
        query_entries: list[dict],
        task_support_pools: dict[tuple[str, str], list[dict]],
        n_shots: int = 5,
        seed: int = 42,
    ):
        super().__init__()
        self.query_entries = list(query_entries)
        self.n_shots = int(n_shots)
        self.seed = int(seed)
        self.task_support_pools = {
            k: _deterministic_task_order(v, k, self.seed)
            for k, v in task_support_pools.items()
        }

    def __len__(self) -> int:
        return len(self.query_entries)

    def _select_support(self, task_key: tuple[str, str], query_label_path: str) -> list[dict]:
        pool = self.task_support_pools[task_key]
        filtered = [e for e in pool if e["label_path"] != query_label_path]
        candidates = filtered if filtered else pool
        if len(candidates) >= self.n_shots:
            return candidates[: self.n_shots]
        # Deterministic wrap-around when fewer than n_shots candidates exist
        return [candidates[i % len(candidates)] for i in range(self.n_shots)]

    def __getitem__(self, idx: int):
        q_item = self.query_entries[idx]
        task_key = q_item["task_key"]
        qx, qy = load_feature_label_pair(q_item["feature_path"], q_item["label_path"])

        support_items = self._select_support(task_key, q_item["label_path"])
        sx_list = []
        sy_list = []
        for s_item in support_items:
            sx, sy = load_feature_label_pair(s_item["feature_path"], s_item["label_path"])
            sx_list.append(sx)
            sy_list.append(sy)

        support_x = np.stack(sx_list, axis=0)
        support_y = np.stack(sy_list, axis=0)
        task_key_str = f"{task_key[0]}/{task_key[1]}"
        return qx, qy, support_x, support_y, task_key_str, q_item["label_path"]


def build_uroute_val_dataset(
    opt: dict, train_dataset: URouteTrainDataset | None = None
) -> URouteEvalDataset:
    """Build deterministic validation dataset using train split as support pool when available."""
    ann_file_val = opt["ann_file_val"]
    dataroot = opt.get("dataroot", None)
    n_shots = int(opt.get("n_shots", 5))
    seed = int(opt.get("seed", 42)) if opt.get("seed", None) is not None else 42
    design_name_target = opt.get("design_name_target", None)

    val_entries, _ = _load_csv_entries(
        ann_file_val, dataroot=dataroot, design_name_target=design_name_target
    )
    if len(val_entries) == 0:
        raise ValueError(f"No validation samples found in '{ann_file_val}'.")
    val_grouped = _group_entries_by_task(val_entries)

    if train_dataset is not None:
        train_task_map = train_dataset.task_to_samples
    elif opt.get("ann_file_train", None) is not None:
        train_entries, _ = _load_csv_entries(opt["ann_file_train"], dataroot=dataroot)
        train_task_map = _group_entries_by_task(train_entries)
    else:
        train_task_map = {}

    query_entries: list[dict] = []
    support_pools: dict[tuple[str, str], list[dict]] = {}
    for task_key, entries in val_grouped.items():
        if task_key in train_task_map and len(train_task_map[task_key]) > 0:
            support_pools[task_key] = train_task_map[task_key]
            query_entries.extend(entries)
        else:
            ordered = _deterministic_task_order(entries, task_key, seed)
            if len(ordered) < 2:
                warnings.warn(
                    f"Unseen validation task {task_key} has only {len(ordered)} sample(s); skipping."
                )
                continue
            n_s = min(n_shots, len(ordered) - 1)
            support_pools[task_key] = ordered[:n_s]
            query_entries.extend(ordered[n_s:])

    if len(query_entries) == 0:
        raise ValueError(f"No validation query samples remained for '{ann_file_val}'.")

    return URouteEvalDataset(
        query_entries=query_entries,
        task_support_pools=support_pools,
        n_shots=n_shots,
        seed=seed,
    )


def build_uroute_test_splits(
    opt: dict,
) -> tuple[URouteEvalDataset | None, URouteEvalDataset, dict]:
    """Partition test CSV per task into strictly disjoint (d_s, d_v, d_t) splits."""
    ann_file_test = opt["ann_file_test"]
    dataroot = opt.get("dataroot", None)
    n_shots = int(opt.get("n_shots", 5))
    seed = int(opt.get("seed", 42)) if opt.get("seed", None) is not None else 42
    design_name_target = opt.get("design_name_target", None)
    test_support_size = opt.get("test_support_size", n_shots)
    test_calib_ratio = float(opt.get("test_calib_ratio", 0.2))
    calib_from_val_csv = bool(opt.get("calib_from_val_csv", False))
    ann_file_val = opt.get("ann_file_val", None)
    ann_file_support_test = opt.get("ann_file_support_test", None)

    test_entries, _ = _load_csv_entries(
        ann_file_test, dataroot=dataroot, design_name_target=design_name_target
    )
    if len(test_entries) == 0:
        raise ValueError(f"No test samples found in '{ann_file_test}'.")
    test_grouped = _group_entries_by_task(test_entries)

    external_support_map: dict[tuple[str, str], list[dict]] = {}
    if ann_file_support_test is not None:
        ext_entries, _ = _load_csv_entries(
            ann_file_support_test,
            dataroot=dataroot,
            design_name_target=design_name_target,
        )
        external_support_map = _group_entries_by_task(ext_entries)

    use_val_csv_calib = calib_from_val_csv and (ann_file_val is not None)
    external_calib_ds: URouteEvalDataset | None = None
    if use_val_csv_calib:
        external_calib_ds = build_uroute_val_dataset(opt, train_dataset=None)

    support_pools: dict[tuple[str, str], list[dict]] = {}
    calib_entries: list[dict] = []
    query_entries: list[dict] = []
    per_task_summary: dict[str, dict[str, int]] = {}

    for task_key, entries in test_grouped.items():
        ordered = _deterministic_task_order(entries, task_key, seed)
        n_total = len(ordered)
        task_key_str = f"{task_key[0]}/{task_key[1]}"

        if task_key in external_support_map and len(external_support_map[task_key]) > 0:
            d_s = external_support_map[task_key]
            remaining = ordered
            same_csv_support = False
        else:
            same_csv_support = True
            if n_total < 2:
                raise ValueError(
                    f"Test task {task_key_str} has only {n_total} sample(s); need at least 2 "
                    "for disjoint support and query."
                )
            if isinstance(test_support_size, float) and 0.0 < test_support_size < 1.0:
                n_s = max(n_shots, int(round(n_total * test_support_size)))
                n_s = min(max(1, n_s), n_total - 1)
            else:
                n_s = int(test_support_size)
                if n_s < 1:
                    raise ValueError(f"test_support_size must be >= 1, got {test_support_size!r}.")
                if n_total <= n_s:
                    raise ValueError(
                        f"Test task {task_key_str} has {n_total} sample(s), not enough for "
                        f"test_support_size={n_s} plus query samples."
                    )
            if n_s < n_shots:
                warnings.warn(
                    f"Test task {task_key_str} support size {n_s} < n_shots={n_shots}; "
                    "support shots will wrap around deterministically."
                )
            d_s = ordered[:n_s]
            remaining = ordered[n_s:]

        if use_val_csv_calib:
            d_v: list[dict] = []
            d_t = remaining
        elif test_calib_ratio > 0.0 and len(remaining) >= 2:
            n_v = max(1, int(round(len(remaining) * test_calib_ratio)))
            n_v = min(n_v, len(remaining) - 1)
            d_v = remaining[:n_v]
            d_t = remaining[n_v:]
        else:
            d_v = []
            d_t = remaining

        if len(d_t) == 0:
            raise ValueError(
                f"Test task {task_key_str} has 0 query samples after split "
                f"(total={n_total}, support={len(d_s)}, calib={len(d_v)})."
            )

        # Verify strict pairwise disjointness within ann_file_test
        s_paths = {e["label_path"] for e in d_s}
        v_paths = {e["label_path"] for e in d_v}
        t_paths = {e["label_path"] for e in d_t}
        if same_csv_support:
            assert s_paths.isdisjoint(v_paths), f"Overlap between d_s and d_v in {task_key_str}"
            assert s_paths.isdisjoint(t_paths), f"Overlap between d_s and d_t in {task_key_str}"
        assert v_paths.isdisjoint(t_paths), f"Overlap between d_v and d_t in {task_key_str}"

        support_pools[task_key] = d_s
        calib_entries.extend(d_v)
        query_entries.extend(d_t)
        per_task_summary[task_key_str] = {
            "total": n_total,
            "support": len(d_s),
            "calib": len(d_v),
            "test": len(d_t),
        }

    if use_val_csv_calib:
        calib_dataset = external_calib_ds
    elif len(calib_entries) > 0:
        calib_dataset = URouteEvalDataset(
            query_entries=calib_entries,
            task_support_pools=support_pools,
            n_shots=n_shots,
            seed=seed,
        )
    else:
        calib_dataset = None

    test_dataset = URouteEvalDataset(
        query_entries=query_entries,
        task_support_pools=support_pools,
        n_shots=n_shots,
        seed=seed,
    )

    split_summary = {
        "n_shots": n_shots,
        "seed": seed,
        "calib_source": "ann_file_val" if use_val_csv_calib else ("test_split" if calib_dataset is not None else "none"),
        "total_support": sum(v["support"] for v in per_task_summary.values()),
        "total_calib": len(calib_dataset) if calib_dataset is not None else 0,
        "total_test": len(test_dataset),
        "per_task": per_task_summary,
    }
    return calib_dataset, test_dataset, split_summary
