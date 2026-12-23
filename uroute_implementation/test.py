"""Few-shot evaluation script for URoute (Aim + Hydra + --specific-design).

Mirrors drc_prediction/test.py outputs and Aim tracking conventions while adding:
  - Few-shot conditioning from test_support.csv (d_s) on test_query.csv (d_t)
  - Strict ``torch.no_grad()`` inference and clean ``test_result/`` reset
  - Exact ``@threshold`` URoute Table II binary metrics (ACC, Precision, TPR, FPR, F1)
  - ``Test AUC ROC``, ``Test PRC``, ``Test Loss (dist)``, ``Test Loss``
  - Per-design summary table (``per_design_summary.csv``) and Aim metrics
"""

import argparse
from collections import defaultdict
import os
import os.path as osp
import shutil
import sys
from typing import Dict, List, Optional

from aim import Run
import hydra
import numpy as np
import omegaconf
from omegaconf import OmegaConf
import pandas as pd
import torch
from tqdm import tqdm

from datasets.build_dataset import build_eval_loader
from datasets.design_parser import extract_tech_node
from datasets.uroute_dataset import validate_channel_config
from models.build_model import build_model
from utils.losses import build_loss
from utils.metrics import build_metric, build_roc_prc_metric, summarize_roc_prc_csv
from utils.seed import set_random_seed

_CLI_DESIGN_NAME_TARGET = None


def _parse_specific_design_arg(argv=None):
    """Parse optional --specific-design CLI flag without interfering with Hydra flags."""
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
    """Resolve design_name_target and route save_path into <save_path>/<design_name>."""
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


def run_test(CFG: dict, cli_design_name_target: Optional[str] = None) -> dict:
    design_name_target = _apply_specific_design_config(CFG, cli_design_name_target)

    run = Run(experiment=CFG.get("experiment_name", "uroute_drc_test"))
    try:
        run["hparams"] = CFG
        if CFG.get("tag"):
            run.add_tag(str(CFG["tag"]))

        if CFG.get("seed") is not None:
            set_random_seed(int(CFG["seed"]))

        validate_channel_config(
            int(CFG.get("in_channels", 4)), CFG.get("feature_channels", None)
        )

        if design_name_target is not None:
            print(f"===> Filtering test dataset for design: {design_name_target}")
            print(f"===> Output save_path: {CFG['save_path']}")

        os.makedirs(CFG["save_path"], exist_ok=True)
        device = resolve_device(CFG)
        print(f"===> Using device: {device}")

        print("===> Loading test dataset")
        eval_opt = dict(CFG)
        eval_opt["ann_file_support"] = CFG["ann_file_test_support"]
        eval_opt["ann_file_query"] = CFG["ann_file_test_query"]
        test_loader = build_eval_loader(eval_opt)
        print(f"===> Test queries: {len(test_loader.dataset)}")

        print("===> Building URoute model")
        model_opt = dict(CFG)
        model_opt["test_mode"] = True
        model = build_model(model_opt).to(device)
        model.eval()

        loss_fn = build_loss(CFG)
        eval_metric_names = list(CFG.get("eval_metric", ["NRMS", "SSIM"]))
        metrics = {k: build_metric(k) for k in eval_metric_names}

        plot_roc = bool(CFG.get("plot_roc", True))
        test_result_dir = osp.join(CFG["save_path"], "test_result")
        if plot_roc:
            # Clear stale predictions so roc_prc.csv reflects only this run
            if osp.exists(test_result_dir):
                shutil.rmtree(test_result_dir)
            os.makedirs(test_result_dir, exist_ok=True)

        loss_sum = 0.0
        n_total = 0
        metric_sums = {k: 0.0 for k in eval_metric_names}
        metric_counts = {k: 0 for k in eval_metric_names}

        design_loss: Dict[str, List[float]] = defaultdict(list)
        design_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        design_node: Dict[str, str] = {}
        preds_ordered: List[str] = []
        pred_designs: Dict[int, str] = {}

        with torch.no_grad():
            with tqdm(total=len(test_loader.dataset), desc="Testing") as bar:
                for idx, (
                    query_x,
                    query_y,
                    support_x,
                    support_y,
                    label_paths,
                    task_names,
                ) in enumerate(test_loader):
                    query_x = query_x.to(device, non_blocking=True)
                    query_y = query_y.to(device, non_blocking=True)
                    support_x = support_x.to(device, non_blocking=True)
                    support_y = support_y.to(device, non_blocking=True)

                    prediction = model(query_x, support_x, support_y)
                    sample_loss = float(loss_fn(prediction, query_y).item())

                    loss_sum += sample_loss
                    n_total += 1
                    run.track(
                        value=sample_loss,
                        name="Test Loss (dist)",
                        context={"subset": "test", "aggregation": "distribution"},
                    )

                    task_name = task_names[0]
                    label_path = label_paths[0]
                    design_loss[task_name].append(sample_loss)
                    design_node[task_name] = extract_tech_node(label_path)

                    pred_cpu = prediction.squeeze(1).detach().cpu()
                    tgt_cpu = query_y.detach().cpu()
                    for m_name, m_fn in metrics.items():
                        val = float(m_fn(tgt_cpu, pred_cpu))
                        if np.isfinite(val):
                            metric_sums[m_name] += val
                            metric_counts[m_name] += 1
                            design_metrics[task_name][m_name].append(val)
                            run.track(
                                value=val,
                                name=f"Test {m_name} (dist)",
                                context={
                                    "subset": "test",
                                    "aggregation": "distribution",
                                },
                            )

                    if plot_roc:
                        stem = osp.splitext(osp.basename(label_path))[0]
                        file_name = f"{stem}.npy"
                        np.save(
                            osp.join(test_result_dir, file_name),
                            prediction.float().detach().cpu().numpy(),
                        )
                        preds_ordered.append(file_name)
                        pred_designs[idx] = task_name

                    bar.update(1)

        avg_loss = loss_sum / n_total if n_total > 0 else float("nan")
        avg_metrics = {
            k: (
                metric_sums[k] / metric_counts[k]
                if metric_counts[k] > 0
                else float("nan")
            )
            for k in eval_metric_names
        }
        print(f"===> Avg. Test Loss: {avg_loss:.6f}")
        run.track(avg_loss, name="Test Loss", context={"subset": "test"})
        for k, v in avg_metrics.items():
            print(f"===> Avg. {k}: {v:.4f} (over {metric_counts[k]} samples)")
            if np.isfinite(v):
                run.track(v, name=f"Test Avg {k}", context={"subset": "test"})

        roc_summary = None
        roc_metric = float("nan")
        prc_metric = float("nan")
        if plot_roc:
            roc_metric, prc_metric = build_roc_prc_metric(
                threshold=float(CFG["threshold"]),
                dataroot=CFG.get("dataroot"),
                ann_file=CFG["ann_file_test_query"],
                save_path=CFG["save_path"],
                preds_ordered=preds_ordered,
            )
            roc_csv = osp.join(CFG["save_path"], "roc_prc.csv")
            roc_summary = summarize_roc_prc_csv(
                roc_csv,
                threshold=float(CFG["threshold"]),
                pred_designs=pred_designs,
            )

            print(f"\n===> AUC of ROC: {roc_metric:.4f}")
            print(f"===> PRC numerator: {prc_metric:.4f}")
            print(
                f"===> [drc_prediction compat] Accuracy: {roc_summary['drc_accuracy']:.4f}, "
                f"Precision: {roc_summary['drc_precision']:.4f}"
            )
            print(
                f"===> [URoute @{roc_summary['selected_threshold']:.4f}] "
                f"ACC: {roc_summary['acc_thr']:.4f} | "
                f"Prec: {roc_summary['precision_thr']:.4f} | "
                f"TPR: {roc_summary['tpr_thr']:.4f} | "
                f"FPR: {roc_summary['fpr_thr']:.4f} | "
                f"F1: {roc_summary['f1_thr']:.4f}"
            )

            # Exact drc_prediction/test.py Aim keys
            run.track(
                roc_summary["drc_accuracy"],
                name="Test Accuracy",
                context={"subset": "test"},
            )
            run.track(
                roc_summary["drc_precision"],
                name="Test Precision",
                context={"subset": "test"},
            )
            run.track(
                roc_summary["tp"], name="Confusion TP", context={"subset": "test"}
            )
            run.track(
                roc_summary["tn"], name="Confusion TN", context={"subset": "test"}
            )
            run.track(
                roc_summary["fp"], name="Confusion FP", context={"subset": "test"}
            )
            run.track(
                roc_summary["fn"], name="Confusion FN", context={"subset": "test"}
            )
            for i, tpr_v in enumerate(roc_summary["macro_tpr"]):
                run.track(tpr_v, name="ROC_TPR", step=i, context={"type": "curve"})
            for i, fpr_v in enumerate(roc_summary["macro_fpr"]):
                run.track(fpr_v, name="ROC_FPR", step=i, context={"type": "curve"})

            # URoute Table II Aim keys
            run.track(roc_metric, name="Test AUC ROC", context={"subset": "test"})
            run.track(prc_metric, name="Test PRC", context={"subset": "test"})
            run.track(
                roc_summary["acc_thr"],
                name="Test Accuracy @thr",
                context={"subset": "test"},
            )
            run.track(
                roc_summary["precision_thr"],
                name="Test Precision @thr",
                context={"subset": "test"},
            )
            run.track(
                roc_summary["tpr_thr"],
                name="Test TPR @thr",
                context={"subset": "test"},
            )
            run.track(
                roc_summary["fpr_thr"],
                name="Test FPR @thr",
                context={"subset": "test"},
            )
            run.track(
                roc_summary["f1_thr"],
                name="Test F1 @thr",
                context={"subset": "test"},
            )

        # Build per_design_summary.csv and log per-design Aim scalars
        rows = []
        for design in sorted(design_loss.keys()):
            d_loss = float(np.mean(design_loss[design]))
            d_row = {
                "design": design,
                "node": design_node.get(design, ""),
                "num_samples": len(design_loss[design]),
                "num_shots": int(CFG.get("num_shots", 5)),
                "support_mode": str(CFG.get("support_mode", "per_query")),
                "support_split_id": int(CFG.get("support_split_id", 0)),
                "loss": d_loss,
            }
            ctx_d = {"subset": "test", "design": design}
            run.track(d_loss, name="Test Loss", context=ctx_d)

            for m_name in eval_metric_names:
                vals = design_metrics[design].get(m_name, [])
                m_avg = float(np.mean(vals)) if vals else float("nan")
                d_row[m_name] = m_avg
                if np.isfinite(m_avg):
                    run.track(m_avg, name=f"Test Avg {m_name}", context=ctx_d)

            if roc_summary is not None and design in roc_summary["per_design"]:
                rd = roc_summary["per_design"][design]
                d_row["AUC_ROC"] = rd["auc_roc"]
                d_row["PRC"] = rd["prc"]
                d_row["ACC_thr"] = rd["acc_thr"]
                d_row["TPR_thr"] = rd["tpr_thr"]
                d_row["FPR_thr"] = rd["fpr_thr"]
                d_row["F1_thr"] = rd["f1_thr"]
                d_row["Precision_thr"] = rd["precision_thr"]

                run.track(rd["auc_roc"], name="Test AUC ROC", context=ctx_d)
                run.track(rd["prc"], name="Test PRC", context=ctx_d)
                run.track(rd["acc_thr"], name="Test Accuracy @thr", context=ctx_d)
                run.track(rd["precision_thr"], name="Test Precision @thr", context=ctx_d)
                run.track(rd["tpr_thr"], name="Test TPR @thr", context=ctx_d)
                run.track(rd["fpr_thr"], name="Test FPR @thr", context=ctx_d)
                run.track(rd["f1_thr"], name="Test F1 @thr", context=ctx_d)
            else:
                for col in (
                    "AUC_ROC",
                    "PRC",
                    "ACC_thr",
                    "TPR_thr",
                    "FPR_thr",
                    "F1_thr",
                    "Precision_thr",
                ):
                    d_row[col] = float("nan")

            rows.append(d_row)

        summary_csv = osp.join(CFG["save_path"], "per_design_summary.csv")
        pd.DataFrame(rows).to_csv(summary_csv, index=False)
        print(f"===> Per-design summary saved to {summary_csv}")

        return {
            "avg_loss": avg_loss,
            "avg_metrics": avg_metrics,
            "roc_auc": roc_metric,
            "prc": prc_metric,
            "roc_summary": roc_summary,
            "per_design_csv": summary_csv,
        }
    finally:
        run.close()


@hydra.main(
    version_base=None, config_path="./config", config_name="uroute_test_merged"
)
def test(CFG: omegaconf.dictconfig.DictConfig):
    cfg_dict = OmegaConf.to_container(CFG, resolve=True)
    run_test(cfg_dict, cli_design_name_target=_CLI_DESIGN_NAME_TARGET)


if __name__ == "__main__":
    _CLI_DESIGN_NAME_TARGET, _remaining_argv = _parse_specific_design_arg(sys.argv[1:])
    sys.argv = [sys.argv[0]] + _remaining_argv
    test()
