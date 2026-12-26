#!/usr/bin/env python3
"""Evaluate single-design trained silo checkpoints on full N14 / N28 test suites.

Discovers the single-design training silos from drc_prediction/files/train_merged.csv
(9 designs) and partitions drc_prediction/files/test_merged.csv by technology node
(N14: 3,589 samples, N28: 3,164 samples). Evaluates each single-design checkpoint
from siloed_training/runs/<design_name>/model_iters_<iter>.pth on N14 and N28 (and
ALL only if explicitly passed via --test-nodes) using Hydra overrides (save_path,
ann_file_test) without modifying test.py.

Results are written incrementally to
siloed_training/results/siloed_test_by_node_results.csv.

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
    ALL_TEST_TARGET,
    COMPLETED_STATUSES,
    DEFAULT_TRAINING_REL,
    DESIGN_ON_NODE_RESULT_COLUMNS,
    SiloedConfig,
    build_node_test_command,
    discover_designs,
    discover_nodes,
    evaluate_silo_on_target,
    load_results_csv,
    recompute_target_from_artifacts,
    select_names,
    upsert_result_row,
    write_node_test_csvs,
    write_silo_configs,
)

DESIGN_ON_NODE_KEY_COLUMNS = (
    DESIGN_ON_NODE_RESULT_COLUMNS[0],
    DESIGN_ON_NODE_RESULT_COLUMNS[1],
)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    defaults = SiloedConfig(training_rel_dir=DEFAULT_TRAINING_REL)
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate single-design trained RouteNetGroupNorm + BiasedMSELoss silo "
            "checkpoints on the full N14 and N28 test suites (and optional ALL). "
            "Writes siloed_test_by_node_results.csv incrementally."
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
        help="Optional subset of single-design training silos to evaluate (default: all 9 designs in train_merged.csv).",
    )
    parser.add_argument(
        "--test-nodes",
        "--test-targets",
        dest="test_nodes",
        nargs="+",
        default=None,
        help="Optional subset of test node targets (default: N14 N28; ALL is also allowed if explicitly passed).",
    )
    parser.add_argument(
        "--training-dir",
        default=DEFAULT_TRAINING_REL,
        help=(
            "Relative directory under drc_prediction/ holding single-design silos "
            f"(default: {DEFAULT_TRAINING_REL})."
        ),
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
        help="Skip (train_silo, test_node) pairs already recorded as ok/partial_roc_fallback in results CSV.",
    )
    parser.add_argument(
        "--recompute-from-logs",
        action="store_true",
        help="Do not run test.py; rebuild results CSV purely from saved logs and roc_prc.csv files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ensure test node CSVs/YAML configs exist and print all test commands without executing them.",
    )
    parser.add_argument(
        "--keep-preds",
        action="store_true",
        help="Keep intermediate eval/<target>/test_result/*.npy files after computing roc_prc.csv.",
    )
    parser.add_argument(
        "--results-csv",
        default=None,
        help=(
            "Override output CSV path "
            "(default: <training-dir>/results/siloed_test_by_node_results.csv)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)

    cfg = SiloedConfig(
        dataroot=args.dataroot,
        gpu=args.gpu,
        seed=args.seed,
        max_iters=args.checkpoint_iter,
        training_rel_dir=args.training_dir,
    )
    results_csv = args.results_csv or cfg.default_design_on_node_results_csv_abs

    train_grouped = discover_designs(cfg.train_merged_abs)
    test_grouped = discover_nodes(cfg.test_merged_abs)
    selected_silos = select_names(list(train_grouped.keys()), args.silos, kind="training silo(s)")
    selected_targets = select_names(
        list(test_grouped.keys()),
        args.test_nodes,
        kind="test node target(s)",
        allow_all_token=True,
        include_all_by_default=False,
    )

    test_counts = {node: len(rows) for node, rows in test_grouped.items()}
    total_test_rows = sum(test_counts.values())
    if not args.recompute_from_logs:
        test_counts = write_node_test_csvs(
            test_merged_path=cfg.test_merged_abs,
            metadata_dir=cfg.metadata_abs_dir,
            selected_targets=selected_targets,
        )
        overwrite = args.overwrite_configs or (args.checkpoint_iter != SiloedConfig().max_iters)
        write_silo_configs(
            designs=selected_silos,
            cfg=cfg,
            checkpoint_iter=args.checkpoint_iter,
            write_train=False,
            write_test=True,
            overwrite=overwrite,
        )

    print("==> Single-design silos on full node test suites configuration")
    print(f"    test configs : {cfg.test_config_abs_dir}")
    print(f"    checkpoint   : model_iters_{args.checkpoint_iter}.pth")
    print(f"    results csv  : {results_csv}")
    print(f"    silos ({len(selected_silos)}): {', '.join(selected_silos)}")
    print(f"    test targets ({len(selected_targets)}):")
    for target in selected_targets:
        count = total_test_rows if target == ALL_TEST_TARGET else test_counts[target]
        print(f"      - {target}: {count} samples")
    if args.recompute_from_logs:
        print("    mode         : recompute-from-logs (no GPU inference)")

    existing_results = (
        load_results_csv(results_csv, columns=DESIGN_ON_NODE_RESULT_COLUMNS)
        if args.resume
        else {}
    )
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
                    key_columns=DESIGN_ON_NODE_KEY_COLUMNS,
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
                    command_builder=build_node_test_command,
                    key_columns=DESIGN_ON_NODE_KEY_COLUMNS,
                )

            if args.dry_run:
                continue

            upsert_result_row(results_csv, record, columns=DESIGN_ON_NODE_RESULT_COLUMNS)
            status = str(record["status"])
            if status == "ok":
                ok_count += 1
            elif status == "partial_roc_fallback":
                fallback_count += 1
            else:
                error_count += 1

    print("\n==> Design-on-node test summary")
    if args.dry_run:
        print(
            f"    Dry run complete: {len(selected_silos) * len(selected_targets)} "
            f"test commands printed."
        )
        return 0

    print(
        f"    ok={ok_count}, partial_roc_fallback={fallback_count}, "
        f"skipped={skipped_count}, errors={error_count}"
    )
    print(f"    results saved to: {results_csv}")
    return 1 if error_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
