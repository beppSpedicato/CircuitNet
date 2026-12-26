#!/usr/bin/env python3
"""End-to-end node-type siloed learning pipeline (RouteNetGN + BiasedMSELoss).

Steps performed:
  1. Discover node-type silos (N14, N28) from drc_prediction/files/train_merged.csv
     and test node subsets from drc_prediction/files/test_merged.csv using the
     exact regex rules from create_fed_metadata.py.
  2. Generate per-node train/test CSVs (train_<node>.csv, test_<node>.csv) and
     train/test Hydra YAML configs under
     drc_prediction/siloed_learning/siloed_training_node/.
  3. Train one RouteNetGroupNorm + BiasedMSELoss model per node silo for
     max_iters (default 100,000 steps).
  4. Evaluate each trained model on N14, N28, and the full test set (ALL) via
     Hydra overrides (save_path, ann_file_test) without modifying test.py,
     cleaning up intermediate test_result/*.npy files after roc_prc.csv is read.
  5. Incrementally store Accuracy, F1, ROC-AUC, NRMS, SSIM (plus Precision and
     Recall) into siloed_training_node/results/siloed_node_test_results.csv.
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
    DEFAULT_NODE_TRAINING_REL,
    DRC_PREDICTION_DIR,
    NODE_RESULT_COLUMNS,
    SiloedConfig,
    build_node_test_command,
    build_train_command,
    discover_nodes,
    evaluate_silo_on_target,
    load_results_csv,
    run_logged_subprocess,
    select_names,
    upsert_result_row,
    validate_train_schedule,
    write_node_test_csvs,
    write_node_train_csvs,
    write_silo_configs,
)

NODE_KEY_COLUMNS = (NODE_RESULT_COLUMNS[0], NODE_RESULT_COLUMNS[1])


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    defaults = SiloedConfig(training_rel_dir=DEFAULT_NODE_TRAINING_REL)
    parser = argparse.ArgumentParser(
        description=(
            "Prepare per-node (N14/N28) metadata/configs, train RouteNetGroupNorm + "
            "BiasedMSELoss models (100k steps each), test on N14, N28, and ALL, and "
            "write a CSV result table under drc_prediction/siloed_learning/siloed_training_node/."
        )
    )
    parser.add_argument("--dataroot", default=defaults.dataroot, help="Dataset root directory on the server.")
    parser.add_argument("--gpu", type=int, default=defaults.gpu, help="CUDA GPU index.")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Random seed.")
    parser.add_argument("--max-iters", type=int, default=defaults.max_iters, help="Training iterations per node silo.")
    parser.add_argument("--save-freq", type=int, default=defaults.save_freq, help="Checkpoint save frequency.")
    parser.add_argument("--python", dest="python_bin", default=sys.executable, help="Python executable for train.py/test.py.")
    parser.add_argument(
        "--nodes",
        "--silos",
        dest="nodes",
        nargs="+",
        default=None,
        help="Optional subset of training nodes to process (default: all nodes in train_merged.csv).",
    )
    parser.add_argument(
        "--test-nodes",
        "--test-targets",
        dest="test_nodes",
        nargs="+",
        default=None,
        help="Optional subset of test targets (default: all nodes in test_merged.csv plus ALL).",
    )
    parser.add_argument(
        "--training-dir",
        default=DEFAULT_NODE_TRAINING_REL,
        help=(
            "Relative output directory under drc_prediction/ "
            f"(default: {DEFAULT_NODE_TRAINING_REL})."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip training when final checkpoint exists and skip test pairs already completed in results CSV.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate per-node CSVs and train/test YAML configs, then exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate per-node CSVs and YAML configs and print all commands without running them.",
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
            "(default: <training-dir>/results/siloed_node_test_results.csv)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    validate_train_schedule(args.max_iters, args.save_freq)

    cfg = SiloedConfig(
        dataroot=args.dataroot,
        gpu=args.gpu,
        seed=args.seed,
        max_iters=args.max_iters,
        save_freq=args.save_freq,
        training_rel_dir=args.training_dir,
    )
    results_csv = args.results_csv or cfg.default_node_results_csv_abs

    train_grouped = discover_nodes(cfg.train_merged_abs)
    test_grouped = discover_nodes(cfg.test_merged_abs)
    selected_nodes = select_names(list(train_grouped.keys()), args.nodes, kind="training node(s)")
    selected_targets = select_names(
        list(test_grouped.keys()),
        args.test_nodes,
        kind="test node target(s)",
        allow_all_token=True,
    )

    print("==> Preparing per-node metadata CSVs and YAML configs")
    train_counts = write_node_train_csvs(
        train_merged_path=cfg.train_merged_abs,
        metadata_dir=cfg.metadata_abs_dir,
        selected_nodes=selected_nodes,
    )
    test_counts = write_node_test_csvs(
        test_merged_path=cfg.test_merged_abs,
        metadata_dir=cfg.metadata_abs_dir,
        selected_targets=selected_targets,
    )
    write_silo_configs(
        designs=selected_nodes,
        cfg=cfg,
        checkpoint_iter=cfg.max_iters,
        write_train=True,
        write_test=True,
        overwrite=True,
    )

    total_test_rows = sum(len(rows) for rows in test_grouped.values())
    print(f"    training dir : {cfg.training_abs_dir}")
    print(f"    metadata dir : {cfg.metadata_abs_dir}")
    print(f"    train configs: {cfg.train_config_abs_dir}")
    print(f"    test configs : {cfg.test_config_abs_dir}")
    print(f"    results csv  : {results_csv}")
    print(f"    train nodes ({len(selected_nodes)}):")
    for node in selected_nodes:
        print(f"      - {node}: {train_counts[node]} samples")
    print(f"    test targets ({len(selected_targets)}):")
    for target in selected_targets:
        count = total_test_rows if target == ALL_TEST_TARGET else test_counts[target]
        print(f"      - {target}: {count} samples")

    if args.prepare_only:
        print("\n==> --prepare-only complete.")
        return 0

    existing_results = load_results_csv(results_csv, columns=NODE_RESULT_COLUMNS) if args.resume else {}
    ok_count = 0
    fallback_count = 0
    skipped_test_count = 0
    error_count = 0

    for node in selected_nodes:
        ckpt_path = cfg.silo_checkpoint_abs(node, cfg.max_iters)
        train_cmd = build_train_command(args.python_bin, node, cfg)

        if args.dry_run:
            print(f"\n[DRY-RUN][TRAIN] {node}: {' '.join(train_cmd)}")
        elif args.resume and osp.isfile(ckpt_path):
            print(f"\n==> Skipping training for node silo '{node}' (checkpoint exists: {ckpt_path})")
        else:
            log_path = cfg.train_log_abs_path(node)
            print(f"\n==> Training node silo '{node}' for {cfg.max_iters} steps")
            print(f"    cmd: {' '.join(train_cmd)}")
            print(f"    log: {log_path}")
            rc, _ = run_logged_subprocess(train_cmd, cwd=DRC_PREDICTION_DIR, log_path=log_path)
            if rc != 0:
                print(f"[ERROR] Training failed for node silo '{node}' (rc={rc}). See {log_path}")
                error_count += 1
                continue
            if not osp.isfile(ckpt_path):
                print(f"[ERROR] Expected checkpoint missing after training node silo '{node}': {ckpt_path}")
                error_count += 1
                continue

        for target in selected_targets:
            if args.resume and not args.dry_run:
                prev = existing_results.get((node, target))
                if prev and prev.get("status") in COMPLETED_STATUSES:
                    print(f"    skipping completed test ({node} -> {target}) [status={prev['status']}]")
                    skipped_test_count += 1
                    continue

            record = evaluate_silo_on_target(
                python_bin=args.python_bin,
                train_design=node,
                eval_target=target,
                cfg=cfg,
                checkpoint_iter=cfg.max_iters,
                keep_preds=args.keep_preds,
                dry_run=args.dry_run,
                command_builder=build_node_test_command,
                key_columns=NODE_KEY_COLUMNS,
            )

            if args.dry_run:
                continue

            upsert_result_row(results_csv, record, columns=NODE_RESULT_COLUMNS)
            status = str(record["status"])
            if status == "ok":
                ok_count += 1
            elif status == "partial_roc_fallback":
                fallback_count += 1
            else:
                error_count += 1

    print("\n==> Node siloed pipeline summary")
    if args.dry_run:
        print(
            f"    Dry run complete: {len(selected_nodes)} train commands and "
            f"{len(selected_nodes) * len(selected_targets)} test commands printed."
        )
        return 0

    print(f"    ok={ok_count}, partial_roc_fallback={fallback_count}, skipped={skipped_test_count}, errors={error_count}")
    print(f"    results saved to: {results_csv}")
    return 1 if error_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
