# Copyright 2022 CircuitNet. All rights reserved.

from __future__ import print_function

import argparse
import os
import os.path as osp
import sys
import hydra
import omegaconf
import numpy as np

from tqdm import tqdm
from aim import Run
from datasets.build_dataset import build_dataset, build_uroute_test_loaders
from utils.metrics import build_metric, build_roc_prc_metric
from models import URouteNet
from models.build_model import build_model
import torch
import pandas as pd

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
        else cfg.get('design_name_target', None)
    )
    if design_name_target is None:
        return None

    new_save_path = osp.join(cfg['save_path'], f"{design_name_target}")
    if omegaconf.OmegaConf.is_config(cfg):
        with omegaconf.open_dict(cfg):
            cfg['design_name_target'] = design_name_target
            cfg['save_path'] = new_save_path
    else:
        cfg['design_name_target'] = design_name_target
        cfg['save_path'] = new_save_path
    return design_name_target


@hydra.main(version_base=None, config_path="./config", config_name="drc_test_correct")
def test(CFG):
    design_name_target = _apply_specific_design_config(CFG, _CLI_DESIGN_NAME_TARGET)
    run = Run(experiment="drc_centralized_test_corrected")
    run['hparams'] = CFG
    CFG = dict(CFG)

    CFG['ann_file'] = CFG['ann_file_test']
    CFG['test_mode'] = True
    if design_name_target is not None:
        print(f"===> Filtering test dataset for design: {design_name_target}")
        print(f"===> Output save_path: {CFG['save_path']}")

    print('===> Building model')
    # Initialize model parameters and load pretrained checkpoint
    model = build_model(dict(CFG))
    use_cpu = bool(CFG.get('cpu', False))
    if use_cpu:
        device = torch.device('cpu')
    else:
        gpu_id = CFG.get('gpu', 0)
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
    model = model.to(device)
    model.eval()
    is_uroute = isinstance(model, URouteNet)

    print('===> Loading datasets')
    if is_uroute:
        run.add_tag('URouteNet')
        test_opt = dict(CFG)
        test_opt.setdefault('test_calib_ratio', 0.0)
        _, dataset, split_summary = build_uroute_test_loaders(test_opt)
        print(f"===> URoute split summary: {split_summary}")
    else:
        dataset = build_dataset(CFG)

    # Build metrics
    metrics = {k:build_metric(k) for k in CFG['eval_metric']}
    avg_metrics = {k:0 for k in CFG['eval_metric']}

    count = 0
    with torch.no_grad():
        with tqdm(total=len(dataset)) as bar:
            for batch in dataset:
                if is_uroute:
                    query_x, query_y, support_x, support_y, _task_key, label_path = batch
                    target = query_y.to(device)
                    prediction = model(
                        query_x.to(device),
                        support_x.to(device),
                        support_y.to(device),
                    )
                else:
                    feature, label, label_path = batch
                    target = label.to(device)
                    prediction = model(feature.to(device))

                for metric, metric_func in metrics.items():
                    metric_v = metric_func(target.cpu(), prediction.squeeze(1).cpu())
                    if metric_v != 1:
                        metric_v = float(metric_v)
                        avg_metrics[metric] += metric_v
                        # Track per-test metric value as a distribution
                        run.track(
                            value=metric_v,
                            name=f"Test {metric} (dist)",
                            context={'subset': 'test', 'aggregation': 'distribution'},
                        )

                if CFG.get('plot_roc', False):
                    save_path = osp.join(CFG['save_path'], 'test_result')
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                    file_name = osp.splitext(osp.basename(label_path[0]))[0]
                    save_path = osp.join(save_path, f'{file_name}.npy')
                    output_final = prediction.float().detach().cpu().numpy()
                    np.save(save_path, output_final)
                    count += 1

                bar.update(1)
    
    for metric, avg_metric in avg_metrics.items():
        print("===> Avg. {}: {:.4f}".format(metric, avg_metric / len(dataset)))

    # eval roc&prc
    if CFG.get('plot_roc', False):
        roc_metric, prc_numerator = build_roc_prc_metric(**CFG)
        

        csv_file = osp.join(CFG['save_path'], 'roc_prc.csv')
        df = pd.read_csv(csv_file, header=None, names=["threshold", "id", "tn", "fp", "fn", "tp"])
        t = df
        no_negatives      = (t["fp"] == 0) & (t["tn"] == 0)
        no_positives      = (t["tp"] == 0) & (t["fn"] == 0)
        no_pred_positives = (t["tp"] == 0) & (t["fp"] == 0)
        df = t[~(no_negatives | no_positives | no_pred_positives)]
        df["pos"] = df["tp"] + df["fn"]
        df["neg"] = df["fp"] + df["tn"]
        valid = df[(df["pos"] > 0) & (df["neg"] > 0)].copy()
        valid["tpr"] = valid["tp"] / valid["pos"]
        valid["fpr"] = valid["fp"] / valid["neg"]
        macro = valid.groupby("threshold")[["fpr", "tpr"]].mean()
        df_filtered = valid.copy()
        accuracy = (df_filtered['tp'].sum() + df_filtered['tn'].sum()) / (df_filtered['tp'].sum() + df_filtered['tn'].sum() + df_filtered['fp'].sum() + df_filtered['fn'].sum())
        precision = df_filtered['tp'].sum() / (df_filtered['tp'].sum() + df_filtered['fp'].sum())

        print("\n===> AUC of ROC. {:.4f}".format(roc_metric))
        print("===> Precision: {:.4f}".format(precision))
        print(f"===> Accuracy @ label>={CFG['threshold']}: {accuracy:.4f}")
        print("===> PRC numerator: {:.4f}".format(prc_numerator))

        run.track(accuracy, name='Test Accuracy', context={'subset': 'test'})
        run.track(precision, name='Test Precision', context={'subset': 'test'})
        run.track(df_filtered['tp'].sum(), name='Confusion TP', context={'subset': 'test'})
        run.track(df_filtered['tn'].sum(), name='Confusion TN', context={'subset': 'test'})
        run.track(df_filtered['fp'].sum(), name='Confusion FP', context={'subset': 'test'})
        run.track(df_filtered['fn'].sum(), name='Confusion FN', context={'subset': 'test'})

        for i in range(len(macro['tpr'])):
            run.track(macro['tpr'].iloc[i], name='ROC_TPR', step=i, context={'type': 'curve'})
        for i in range(len(macro['fpr'])):
            run.track(macro['fpr'].iloc[i], name='ROC_FPR', step=i, context={'type': 'curve'})


if __name__ == "__main__":
    _CLI_DESIGN_NAME_TARGET, _remaining_argv = _parse_specific_design_arg(sys.argv[1:])
    sys.argv = [sys.argv[0]] + _remaining_argv
    test()
