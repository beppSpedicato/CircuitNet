"""Per-sample augmented DRC metrics for URoute (mirrors drc_prediction/)."""

import argparse
from functools import partial
import os
import os.path as osp
import sys
from typing import Optional

from aim import Run
import hydra
import numpy as np
import omegaconf
from omegaconf import OmegaConf
import pandas as pd
import torch
from tqdm import tqdm

from datasets.build_dataset import build_eval_loader
from datasets.uroute_dataset import validate_channel_config
from models.build_model import build_model
from utils.metrics import build_metric
from utils.seed import set_random_seed

METRICS = [
    "NRMS",
    "NRMS_design_with_violations",
    "NRMS_nonzero",
    "MAE",
    "MAE_design_with_violations",
    "MAE_nonzero",
]
# Reported in DRC violations per cell instead of normalized label units.
SCALED_METRICS = ["MAE", "MAE_design_with_violations", "MAE_nonzero"]

_CLI_DESIGN_NAME_TARGET = None


def _parse_specific_design_arg(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--specific-design",
        dest="design_name_target",
        default=None,
        type=str,
    )
    args, remaining_argv = parser.parse_known_args(argv)
    return args.design_name_target, remaining_argv


def _apply_specific_design_config(cfg, cli_design_name_target=None):
    design_name_target = (
        cli_design_name_target
        if cli_design_name_target is not None
        else cfg.get("design_name_target", None)
    )
    if design_name_target is None:
        return None
    new_save_path = osp.join(cfg["save_path"], f"{design_name_target}")
    if omegaconf.OmegaConf.is_config(cfg):
        with omegaconf.open_dict(cfg):
            cfg["design_name_target"] = design_name_target
            cfg["save_path"] = new_save_path
    else:
        cfg["design_name_target"] = design_name_target
        cfg["save_path"] = new_save_path
    return design_name_target


def resolve_device(CFG: dict) -> torch.device:
    if CFG.get("cpu", False) or not torch.cuda.is_available():
        return torch.device("cpu")
    gpu_id = int(CFG.get("gpu_id", CFG.get("gpu", 0)))
    torch.cuda.set_device(gpu_id)
    return torch.device(f"cuda:{gpu_id}")


def run_augmented_metrics(
    CFG: dict, cli_design_name_target: Optional[str] = None
) -> pd.DataFrame:
    design_name_target = _apply_specific_design_config(CFG, cli_design_name_target)

    run = Run(experiment=CFG.get("experiment_name", "uroute_drc_augmented_metrics"))
    try:
        run["hparams"] = CFG
        if CFG.get("tag"):
            run.add_tag(str(CFG["tag"]))

        if CFG.get("seed") is not None:
            set_random_seed(int(CFG["seed"]))

        validate_channel_config(
            int(CFG.get("in_channels", 4)), CFG.get("feature_channels", None)
        )

        label_scale = float(CFG.get("label_scale", 200))
        device = resolve_device(CFG)
        print(f"===> Using device: {device}")

        print("===> Loading test dataset")
        eval_opt = dict(CFG)
        eval_opt["ann_file_support"] = CFG["ann_file_test_support"]
        eval_opt["ann_file_query"] = CFG["ann_file_test_query"]
        dataset = build_eval_loader(eval_opt)

        print("===> Building URoute model")
        model_opt = dict(CFG)
        model_opt["test_mode"] = True
        model = build_model(model_opt).to(device)
        model.eval()

        metrics = {k: build_metric(k) for k in METRICS}
        for k in SCALED_METRICS:
            metrics[k] = partial(metrics[k], label_scale=label_scale)

        avg_metrics = {k: 0.0 for k in METRICS}
        n_defined = {k: 0 for k in METRICS}
        rows = []

        with torch.no_grad():
            with tqdm(total=len(dataset.dataset), desc="Augmented metrics") as bar:
                for (
                    query_x,
                    query_y,
                    support_x,
                    support_y,
                    label_paths,
                    task_names,
                ) in dataset:
                    query_x = query_x.to(device, non_blocking=True)
                    query_y = query_y.to(device, non_blocking=True)
                    support_x = support_x.to(device, non_blocking=True)
                    support_y = support_y.to(device, non_blocking=True)

                    prediction = model(query_x, support_x, support_y)
                    pred_cpu = prediction.squeeze(1).detach().cpu()
                    tgt_cpu = query_y.detach().cpu()

                    row = {
                        "sample": osp.splitext(osp.basename(label_paths[0]))[0],
                        "design": task_names[0],
                        "violating_cells": int((tgt_cpu > 0).sum().item()),
                    }
                    for metric, metric_func in metrics.items():
                        metric_v = float(metric_func(tgt_cpu, pred_cpu))
                        row[metric] = metric_v
                        # NaN = undefined on this sample: kept in CSV, excluded from mean
                        if not np.isnan(metric_v):
                            avg_metrics[metric] += metric_v
                            n_defined[metric] += 1
                            run.track(
                                value=metric_v,
                                name=f"Test {metric} (dist)",
                                context={
                                    "subset": "test",
                                    "aggregation": "distribution",
                                },
                            )
                    rows.append(row)
                    bar.update(1)

        df = pd.DataFrame(rows)
        os.makedirs(CFG["save_path"], exist_ok=True)
        csv_path = osp.join(CFG["save_path"], "augmented_metrics.csv")
        df.to_csv(csv_path, index=False)
        print(f"===> Per-sample metrics saved to {csv_path}")

        n_with_violations = int((df["violating_cells"] > 0).sum()) if len(df) else 0
        print(f"===> Samples with at least one violation: {n_with_violations}/{len(df)}")
        run.track(len(df), name="Test samples", context={"subset": "test"})
        run.track(
            n_with_violations,
            name="Test samples with violations",
            context={"subset": "test"},
        )

        for metric in METRICS:
            n = n_defined[metric]
            avg = avg_metrics[metric] / n if n else float("nan")
            print(f"===> Avg. {metric}: {avg:.4f} (over {n} samples)")
            if np.isfinite(avg):
                run.track(avg, name=f"Test Avg {metric}", context={"subset": "test"})

        if len(df):
            for design, g in df.groupby("design", sort=True):
                ctx_d = {"subset": "test", "design": design}
                for metric in METRICS:
                    vals = g[metric].dropna()
                    if len(vals):
                        run.track(
                            float(vals.mean()),
                            name=f"Test Avg {metric}",
                            context=ctx_d,
                        )

        return df
    finally:
        run.close()


@hydra.main(
    version_base=None, config_path="./config", config_name="uroute_augmented_metrics"
)
def evaluate(CFG: omegaconf.dictconfig.DictConfig):
    cfg_dict = OmegaConf.to_container(CFG, resolve=True)
    run_augmented_metrics(cfg_dict, cli_design_name_target=_CLI_DESIGN_NAME_TARGET)


if __name__ == "__main__":
    _CLI_DESIGN_NAME_TARGET, _remaining_argv = _parse_specific_design_arg(sys.argv[1:])
    sys.argv = [sys.argv[0]] + _remaining_argv
    evaluate()
