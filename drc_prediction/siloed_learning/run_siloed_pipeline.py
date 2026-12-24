#!/usr/bin/env python3
"""End-to-end siloed learning pipeline for CircuitNet DRC (RouteNetGN + BiasedMSELoss).

Steps performed:
  1. Discover design_name silos from drc_prediction/files/train_merged.csv and
     test design identities from drc_prediction/files/test_merged.csv using the
     exact regex rules from create_fed_metadata.py.
  2. Generate per-silo training CSVs (train_<design_name>.csv) and train/test
     Hydra YAML configs under drc_prediction/siloed_learning/siloed_training/.
  3. Train one RouteNetGroupNorm + BiasedMSELoss model per silo for max_iters
     (default 100,000 steps).
  4. Evaluate each trained model on every design identity in test_merged.csv and
     on the entire test set (ALL), cleaning up intermediate test_result/*.npy
     files after roc_prc.csv is processed.
  5. Incrementally store Accuracy, F1, ROC-AUC, NRMS, SSIM (plus Precision and
     Recall) into siloed_training/results/siloed_test_results.csv.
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
    DRC_PREDICTION_DIR,
    SiloedConfig,
    build_train_command,
    discover_designs,
    evaluate_silo_on_target,
    load_results_csv,
    run_logged_subprocess,
    select_names,
    upsert_result_row,
    validate_train_schedule,
    write_silo_configs,
    write_silo_train_csvs,
)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    defaults = SiloedConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Prepare per-silo metadata/configs, train RouteNetGroupNorm + BiasedMSELoss "
            "models (100k steps each), test on each test design + ALL, and write a CSV "
            "result table under drc_prediction/siloed_learning/siloed_training/."
        )
    )
    parser.add_argument("--dataroot", default=defaults.dataroot, help="Dataset root directory on the server.")
    parser.add_argument("--gpu", type=int, default=defaults.gpu, help="CUDA GPU index.")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Random seed.")
    parser.add_argument("--max-iters", type=int, default=defaults.max_iters, help="Training iterations per silo.")
    parser.add_argument("--save-freq", type=int, default=defaults.save_freq, help="Checkpoint save frequency.")
    parser.add_argument("--python", dest="python_bin", default=sys.executable, help="Python executable for train.py/test.py.")
    parser.add_argument(
        "--silos",
        nargs="+",
        default=None,
        help="Optional subset of training design names to process (default: all designs in train_merged.csv).",
    )
    parser.add_argument(
        "--test-designs",
        nargs="+",
        default=None,
        help="Optional subset of test targets (default: all designs in test_merged.csv plus ALL).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip training when final checkpoint exists and skip test pairs already completed in results CSV.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate per-silo CSVs and train/test YAML configs, then exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate per-silo CSVs and YAML configs and print all commands without running them.",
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
    validate_train_schedule(args.max_iters, args.save_freq)

    cfg = SiloedConfig(
        dataroot=args.dataroot,
        gpu=args.gpu,
        seed=args.seed,
        max_iters=args.max_iters,
        save_freq=args.save_freq,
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

    print("==> Preparing per-silo metadata CSVs and YAML configs")
    counts = write_silo_train_csvs(
        train_merged_path=cfg.train_merged_abs,
        metadata_dir=cfg.metadata_abs_dir,
        selected_silos=selected_silos,
    )
    write_silo_configs(
        designs=selected_silos,
        cfg=cfg,
        checkpoint_iter=cfg.max_iters,
        write_train=True,
        write_test=True,
        overwrite=True,
    )

    print(f"    training dir : {cfg.training_abs_dir}")
    print(f"    metadata dir : {cfg.metadata_abs_dir}")
    print(f"    train configs: {cfg.train_config_abs_dir}")
    print(f"    test configs : {cfg.test_config_abs_dir}")
    print(f"    results csv  : {results_csv}")
    print(f"    silos ({len(selected_silos)}):")
    for silo in selected_silos:
        print(f"      - {silo}: {counts[silo]} samples")
    print(f"    test targets ({len(selected_targets)}): {', '.join(selected_targets)}")

    if args.prepare_only:
        print("\n==> --prepare-only complete.")
        return 0

    existing_results = load_results_csv(results_csv) if args.resume else {}
    ok_count = 0
    fallback_count = 0
    skipped_test_count = 0
    error_count = 0

    for silo in selected_silos:
        ckpt_path = cfg.silo_checkpoint_abs(silo, cfg.max_iters)
        train_cmd = build_train_command(args.python_bin, silo, cfg)

        if args.dry_run:
            print(f"\n[DRY-RUN][TRAIN] {silo}: {' '.join(train_cmd)}")
        elif args.resume and osp.isfile(ckpt_path):
            print(f"\n==> Skipping training for silo '{silo}' (checkpoint exists: {ckpt_path})")
        else:
            log_path = cfg.train_log_abs_path(silo)
            print(f"\n==> Training silo '{silo}' for {cfg.max_iters} steps")
            print(f"    cmd: {' '.join(train_cmd)}")
            print(f"    log: {log_path}")
            rc, _ = run_logged_subprocess(train_cmd, cwd=DRC_PREDICTION_DIR, log_path=log_path)
            if rc != 0:
                print(f"[ERROR] Training failed for silo '{silo}' (rc={rc}). See {log_path}")
                error_count += 1
                continue
            if not osp.isfile(ckpt_path):
                print(f"[ERROR] Expected checkpoint missing after training silo '{silo}': {ckpt_path}")
                error_count += 1
                continue

        for target in selected_targets:
            if args.resume and not args.dry_run:
                prev = existing_results.get((silo, target))
                if prev and prev.get("status") in COMPLETED_STATUSES:
                    print(f"    skipping completed test ({silo} -> {target}) [status={prev['status']}]")
                    skipped_test_count += 1
                    continue

            record = evaluate_silo_on_target(
                python_bin=args.python_bin,
                train_design=silo,
                eval_target=target,
                cfg=cfg,
                checkpoint_iter=cfg.max_iters,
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

    print("\n==> Siloed pipeline summary")
    if args.dry_run:
        print(
            f"    Dry run complete: {len(selected_silos)} train commands and "
            f"{len(selected_silos) * len(selected_targets)} test commands printed."
        )
        return 0

    print(f"    ok={ok_count}, partial_roc_fallback={fallback_count}, skipped={skipped_test_count}, errors={error_count}")
    print(f"    results saved to: {results_csv}")
    return 1 if error_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
