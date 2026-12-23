#!/usr/bin/env python3
"""Deterministic per-task 60% / 20% / 20% splitter for URoute (stdlib only).

Reads the read-only ``files/train_merged.csv`` and ``files/test_merged.csv``
files, preserves their exact design-level D_train / D_test assignment, and
splits each design task independently into three disjoint subsets:
  - ``d_s`` (support split, default 60%)
  - ``d_v`` (validation split, default 20%)
  - ``d_t`` (query/test split, default 20%)

Outputs:
  - ``<out_dir>/train_support.csv``, ``train_val.csv``, ``train_query.csv``
  - ``<out_dir>/test_support.csv``,  ``test_val.csv``,  ``test_query.csv``
  - ``<out_dir>/split_summary.json``
"""

import argparse
import hashlib
import json
import os
import os.path as osp
import random
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from datasets.design_parser import extract_design_name, extract_tech_node  # noqa: E402

Pair = Tuple[str, str]


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fin:
        for chunk in iter(lambda: fin.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv_pairs(csv_path: str, dataroot: str = None) -> List[Pair]:
    pairs: List[Pair] = []
    seen = set()
    with open(csv_path, "r", encoding="utf-8") as fin:
        for line_no, raw in enumerate(fin, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 2:
                raise ValueError(
                    f"Malformed row {line_no} in {csv_path!r}: expected 2 columns, got {len(parts)}"
                )
            feat, lab = parts[0].strip(), parts[1].strip()
            pair = (feat, lab)
            if pair in seen:
                raise ValueError(
                    f"Duplicate row at line {line_no} in {csv_path!r}: {pair}"
                )
            if dataroot is not None:
                feat_abs = osp.join(dataroot, feat)
                lab_abs = osp.join(dataroot, lab)
                if not osp.exists(feat_abs):
                    raise FileNotFoundError(f"Missing feature file: {feat_abs}")
                if not osp.exists(lab_abs):
                    raise FileNotFoundError(f"Missing label file: {lab_abs}")
            seen.add(pair)
            pairs.append(pair)
    if not pairs:
        raise ValueError(f"No rows loaded from {csv_path!r}")
    return pairs


def _write_csv_pairs(csv_path: str, pairs: List[Pair]) -> None:
    os.makedirs(osp.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", encoding="utf-8") as fout:
        for feat, lab in pairs:
            fout.write(f"{feat},{lab}\n")


def _subseed(base_seed: int, split_kind: str, design_name: str) -> int:
    digest = hashlib.sha256(
        f"{base_seed}:{split_kind}:{design_name}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _partition_split(
    pairs: List[Pair],
    split_kind: str,
    support_ratio: float,
    val_ratio: float,
    seed: int,
    min_support_size: int,
) -> Tuple[List[Pair], List[Pair], List[Pair], Dict[str, dict]]:
    by_design: Dict[str, List[Pair]] = defaultdict(list)
    node_by_design: Dict[str, str] = {}
    for feat, lab in pairs:
        design = extract_design_name(lab)
        node = extract_tech_node(lab)
        by_design[design].append((feat, lab))
        if design in node_by_design and node_by_design[design] != node:
            raise ValueError(
                f"Inconsistent tech nodes for design {design!r}: "
                f"{node_by_design[design]} vs {node}"
            )
        node_by_design[design] = node

    d_s_all: List[Pair] = []
    d_v_all: List[Pair] = []
    d_t_all: List[Pair] = []
    summary_by_design: Dict[str, dict] = {}

    for design in sorted(by_design.keys()):
        items = list(by_design[design])
        rng = random.Random(_subseed(seed, split_kind, design))
        rng.shuffle(items)

        n = len(items)
        n_s = int(round(n * support_ratio))
        n_v = int(round(n * val_ratio))
        n_t = n - n_s - n_v

        if n_s < min_support_size:
            raise ValueError(
                f"[{split_kind}] Design {design!r} has support size {n_s} < "
                f"min_support_size={min_support_size} (total={n})."
            )
        if n_v < 1 or n_t < 1:
            raise ValueError(
                f"[{split_kind}] Design {design!r} produced empty val/query split "
                f"(total={n}, n_s={n_s}, n_v={n_v}, n_t={n_t})."
            )

        ds = items[:n_s]
        dv = items[n_s : n_s + n_v]
        dt = items[n_s + n_v :]

        # Strict disjointness checks within design
        ds_set, dv_set, dt_set = set(ds), set(dv), set(dt)
        if (ds_set & dv_set) or (ds_set & dt_set) or (dv_set & dt_set):
            raise RuntimeError(f"Overlapping splits detected for design {design!r}")
        if len(ds) + len(dv) + len(dt) != n:
            raise RuntimeError(f"Count mismatch for design {design!r}")

        d_s_all.extend(ds)
        d_v_all.extend(dv)
        d_t_all.extend(dt)

        summary_by_design[design] = {
            "node": node_by_design[design],
            "total": n,
            "support": n_s,
            "val": n_v,
            "query": n_t,
            "support_pct": round(100.0 * n_s / n, 2),
            "val_pct": round(100.0 * n_v / n, 2),
            "query_pct": round(100.0 * n_t / n, 2),
        }

    return d_s_all, d_v_all, d_t_all, summary_by_design


def partition_dataset(
    train_csv: str,
    test_csv: str,
    out_dir: str,
    support_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
    min_support_size: int = 7,
    dataroot: str = None,
) -> dict:
    if not (0.0 < support_ratio < 1.0):
        raise ValueError(f"support_ratio must be in (0, 1), got {support_ratio}")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if support_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"support_ratio + val_ratio must be < 1.0, got {support_ratio + val_ratio}"
        )

    train_pairs = _read_csv_pairs(train_csv, dataroot=dataroot)
    test_pairs = _read_csv_pairs(test_csv, dataroot=dataroot)

    # Cross-split isolation checks
    train_rows = set(train_pairs)
    test_rows = set(test_pairs)
    row_overlap = train_rows & test_rows
    if row_overlap:
        raise ValueError(
            f"Found {len(row_overlap)} overlapping rows between train and test CSVs."
        )

    train_designs = {extract_design_name(lab) for _, lab in train_pairs}
    test_designs = {extract_design_name(lab) for _, lab in test_pairs}
    design_overlap = train_designs & test_designs
    if design_overlap:
        raise ValueError(
            f"Found overlapping designs between train and test CSVs: {sorted(design_overlap)}"
        )

    tr_s, tr_v, tr_t, tr_summary = _partition_split(
        train_pairs, "train", support_ratio, val_ratio, seed, min_support_size
    )
    te_s, te_v, te_t, te_summary = _partition_split(
        test_pairs, "test", support_ratio, val_ratio, seed, min_support_size
    )

    os.makedirs(out_dir, exist_ok=True)
    outputs = {
        "train_support": osp.join(out_dir, "train_support.csv"),
        "train_val": osp.join(out_dir, "train_val.csv"),
        "train_query": osp.join(out_dir, "train_query.csv"),
        "test_support": osp.join(out_dir, "test_support.csv"),
        "test_val": osp.join(out_dir, "test_val.csv"),
        "test_query": osp.join(out_dir, "test_query.csv"),
    }
    _write_csv_pairs(outputs["train_support"], tr_s)
    _write_csv_pairs(outputs["train_val"], tr_v)
    _write_csv_pairs(outputs["train_query"], tr_t)
    _write_csv_pairs(outputs["test_support"], te_s)
    _write_csv_pairs(outputs["test_val"], te_v)
    _write_csv_pairs(outputs["test_query"], te_t)

    summary = {
        "params": {
            "train_csv": train_csv,
            "test_csv": test_csv,
            "out_dir": out_dir,
            "support_ratio": support_ratio,
            "val_ratio": val_ratio,
            "query_ratio": round(1.0 - support_ratio - val_ratio, 6),
            "seed": seed,
            "min_support_size": min_support_size,
            "dataroot_checked": dataroot is not None,
        },
        "train": {
            "num_designs": len(tr_summary),
            "total": len(train_pairs),
            "support": len(tr_s),
            "val": len(tr_v),
            "query": len(tr_t),
            "designs": tr_summary,
        },
        "test": {
            "num_designs": len(te_summary),
            "total": len(test_pairs),
            "support": len(te_s),
            "val": len(te_v),
            "query": len(te_t),
            "designs": te_summary,
        },
        "checks": {
            "train_test_design_overlap": 0,
            "train_test_row_overlap": 0,
        },
        "sha256": {
            "inputs": {
                "train_csv": _sha256_file(train_csv),
                "test_csv": _sha256_file(test_csv),
            },
            "outputs": {k: _sha256_file(p) for k, p in outputs.items()},
        },
    }

    summary_path = osp.join(out_dir, "split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fout:
        json.dump(summary, fout, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Partition train_merged.csv and test_merged.csv into per-task 60/20/20 splits."
    )
    parser.add_argument(
        "--train_csv",
        default=osp.join(_ROOT, "files", "train_merged.csv"),
        help="Path to input train CSV (feature,label).",
    )
    parser.add_argument(
        "--test_csv",
        default=osp.join(_ROOT, "files", "test_merged.csv"),
        help="Path to input test CSV (feature,label).",
    )
    parser.add_argument(
        "--out_dir",
        default=osp.join(_ROOT, "files", "splits"),
        help="Output directory for split CSVs and split_summary.json.",
    )
    parser.add_argument("--support_ratio", type=float, default=0.6)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_support_size", type=int, default=7)
    parser.add_argument(
        "--dataroot",
        default=None,
        help="Optional dataset root; if provided, verifies every .npy file exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = partition_dataset(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        out_dir=args.out_dir,
        support_ratio=args.support_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_support_size=args.min_support_size,
        dataroot=args.dataroot,
    )
    for split_name in ("train", "test"):
        info = summary[split_name]
        print(
            f"=== {split_name.upper()} ({info['num_designs']} designs, total={info['total']}) ==="
        )
        for design, stats in info["designs"].items():
            print(
                f"  {design:15s} ({stats['node']}): total={stats['total']:5d} -> "
                f"d_s={stats['support']:4d} ({stats['support_pct']:4.1f}%), "
                f"d_v={stats['val']:4d} ({stats['val_pct']:4.1f}%), "
                f"d_t={stats['query']:4d} ({stats['query_pct']:4.1f}%)"
            )
        print(
            f"  SUM: d_s={info['support']}, d_v={info['val']}, d_t={info['query']}"
        )
    print(f"Summary saved to {osp.join(args.out_dir, 'split_summary.json')}")


if __name__ == "__main__":
    main()
