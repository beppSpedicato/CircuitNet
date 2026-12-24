#!/usr/bin/env python3
"""Backup test-only script for CircuitNet DRC siloed learning checkpoints.

Evaluates already-trained silo checkpoints on every design identity in
test_merged.csv and on the entire test set (ALL), cleans up intermediate
test_result/*.npy files after roc_prc.csv is processed, and writes/updates
siloed_training/results/siloed_test_results.csv.

Also supports ``--recompute-from-logs`` to rebuild the results CSV purely from
existing log files and roc_prc.csv outputs with zero GPU re-inference.
"""

from __future__ import annotations

import argparse
import os.path as osp
import sys
from typing import List

SCRIPT_DIR = osp.dirname(osp.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from siloed_utils import (  # noqa: E402
    COMPLETED_STATUSES,
    SiloedConfig,
    discover_designs,
    evaluate_silo_on_target,
    load_results_csv,
    recompute_target_from_artifacts,
    select_names,
    upsert_result_row,
    write_silo_configs,
)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    defaults = SiloedConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Backup test-only runner for trained siloed RouteNetGroupNorm + BiasedMSELoss "
            "checkpoints. Rebuilds siloed_test_results.csv incrementally."
        )
    )
    parser.add_argument("--dataroot", default=defaults.dataroot, help="Dataset root directory on the server.")
    parser.add_argument("--gpu", type=int, default=defaults.gpu, help="CUDA GPU index.")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Random seed.")
    parser.add_argument(
        "--checkpoint-iter",
        type=int,
        default=defaults.max_iters,
        help="Checkpoint iteration to evaluate (default: 100000).",
    )
    parser.add_argument("--python", dest="python_bin", default=sys.executable, help="Python executable for test.py.")
    parser.add_argument(
        "--silos",
        nargs="+",
        default=None,
        help="Optional subset of training design names to evaluate (default: all designs in train_merged.csv).",
    )
    parser.add_argument(
        "--test-designs",
        nargs="+",
        default=None,
        help="Optional subset of test targets (default: all designs in test_merged.csv plus ALL).",
    )
    parser.add_argument(
        "--overwrite-configs",
        action="store_true",
        help="Regenerate test YAML configs even if they already exist.",
    )
    parser.add_argument(
        "--skip-missing-checkpoints",
        action="store_true",
        help="Warn and skip silos whose checkpoint file does not exist instead of failing.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (train_silo, test_design) pairs already recorded as ok/partial_roc_fallback in results CSV.",
    )
    parser.add_argument(
        "--recompute-from-logs",
        action="store_true",
        help="Do not run test.py; rebuild results CSV purely from saved logs and roc_prc.csv files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ensure test YAML configs exist and print all test commands without executing them.",
    )
    parser.add_argument(
        "--keep-preds",
        action="store_true",
        help="Keep intermediate eval/<target>/test_result/*.npy files after computing roc_prc.csv.",
    )
    parser.add_argument(
        "--results-csv",
        default=None,
        help="Override output CSV path (default: siloed_learning/siloed_training/results/siloed_test_results.csv).",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)

    cfg = SiloedConfig(
        dataroot=args.dataroot,
        gpu=args.gpu,
        seed=args.seed,
        max_iters=args.checkpoint_iter,
    )
    results_csv = args.results_csv or cfg.default_results_csv_abs

    train_grouped = discover_designs(cfg.train_merged_abs)
    test_grouped = discover_designs(cfg.test_merged_abs)
    selected_silos = select_names(list(train_grouped.keys()), args.silos, kind="training silo(s)")
    selected_targets = select_names(
        list(test_grouped.keys()),
        args.test_designs,
        kind="test target(s)",
        allow_all_token=True,
    )

    if not args.recompute_from_logs:
        overwrite = args.overwrite_configs or (args.checkpoint_iter != SiloedConfig().max_iters)
        write_silo_configs(
            designs=selected_silos,
            cfg=cfg,
            checkpoint_iter=args.checkpoint_iter,
            write_train=False,
            write_test=True,
            overwrite=overwrite,
        )

    print("==> Siloed test-only configuration")
    print(f"    test configs : {cfg.test_config_abs_dir}")
    print(f"    checkpoint   : model_iters_{args.checkpoint_iter}.pth")
    print(f"    results csv  : {results_csv}")
    print(f"    silos ({len(selected_silos)}): {', '.join(selected_silos)}")
    print(f"    test targets ({len(selected_targets)}): {', '.join(selected_targets)}")
    if args.recompute_from_logs:
        print("    mode         : recompute-from-logs (no GPU inference)")

    existing_results = load_results_csv(results_csv) if args.resume else {}
    ok_count = 0
    fallback_count = 0
    skipped_count = 0
    error_count = 0

    for silo in selected_silos:
        if not args.recompute_from_logs and not args.dry_run:
            ckpt_path = cfg.silo_checkpoint_abs(silo, args.checkpoint_iter)
            if not osp.isfile(ckpt_path):
                message = f"Checkpoint not found for silo '{silo}': {ckpt_path}"
                if args.skip_missing_checkpoints:
                    print(f"[WARN] {message} — skipping.")
                    skipped_count += len(selected_targets)
                    continue
                print(f"[ERROR] {message}")
                error_count += 1
                continue

        for target in selected_targets:
            if args.resume and not args.dry_run:
                prev = existing_results.get((silo, target))
                if prev and prev.get("status") in COMPLETED_STATUSES:
                    print(f"    skipping completed test ({silo} -> {target}) [status={prev['status']}]")
                    skipped_count += 1
                    continue

            if args.recompute_from_logs:
                record = recompute_target_from_artifacts(
                    train_design=silo,
                    eval_target=target,
                    cfg=cfg,
                    checkpoint_iter=args.checkpoint_iter,
                )
            else:
                record = evaluate_silo_on_target(
                    python_bin=args.python_bin,
                    train_design=silo,
                    eval_target=target,
                    cfg=cfg,
                    checkpoint_iter=args.checkpoint_iter,
                    keep_preds=args.keep_preds,
                    dry_run=args.dry_run,
                )

            if args.dry_run:
                continue

            upsert_result_row(results_csv, record)
            status = str(record["status"])
            if status == "ok":
                ok_count += 1
            elif status == "partial_roc_fallback":
                fallback_count += 1
            else:
                error_count += 1

    print("\n==> Test-only summary")
    if args.dry_run:
        print(
            f"    Dry run complete: {len(selected_silos) * len(selected_targets)} "
            f"test commands printed."
        )
        return 0

    print(f"    ok={ok_count}, partial_roc_fallback={fallback_count}, skipped={skipped_count}, errors={error_count}")
    print(f"    results saved to: {results_csv}")
    return 1 if error_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
