"""Evaluation metrics porting drc_prediction/utils/metrics.py + URoute Table II metrics.

Hardening over drc_prediction/utils/metrics.py:
  - Replaces ``os.system`` calls with ``shutil`` inside ``try ... finally``.
  - Clamps multiprocessing pool size to ``max(1, min(cpu_count, 8))``.
  - Computes pixel count dynamically (``target_test.size``) rather than hardcoding 256*256.
  - Guards spline interpolation in ``roc_prc()`` when fewer than 4 unique points exist.
  - Adds ``compute_binary_metrics_from_counts()`` and ``summarize_roc_prc_csv()``
    for both drc_prediction-compatible filtered metrics and exact ``@threshold``
    URoute Table II metrics (ACC, Precision, TPR, FPR, F1, AUC, PRC).
"""

import csv
from functools import partial, wraps
from inspect import getfullargspec
import math
import multiprocessing as mul
import os
import os.path as osp
import pathlib
import shutil
import tempfile
import uuid
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline
from scipy.stats import wasserstein_distance
from skimage.metrics import mean_squared_error, normalized_root_mse
from sklearn.metrics import confusion_matrix, mean_absolute_error
import torch

import utils.metrics as metrics

__all__ = [
    "psnr",
    "ssim",
    "nrms",
    "emd",
    "nrms_design_with_violations",
    "nrms_nonzero",
    "mae",
    "mae_design_with_violations",
    "mae_nonzero",
    "build_metric",
    "build_roc_prc_metric",
    "compute_binary_metrics_from_counts",
    "summarize_roc_prc_csv",
]


def mkdir_or_exist(dir_name, mode=0o777):
    if dir_name == "":
        return
    os.makedirs(osp.expanduser(dir_name), mode=mode, exist_ok=True)


def input_converter(apply_to=None):
    def input_converter_wrapper(old_func):
        @wraps(old_func)
        def new_func(*args, **kwargs):
            args_info = getfullargspec(old_func)
            args_to_cast = args_info.args if apply_to is None else apply_to
            new_args = []
            if args:
                arg_names = args_info.args[: len(args)]
                for i, arg_name in enumerate(arg_names):
                    if arg_name in args_to_cast:
                        new_args.append(tensor2img(args[i]))
                    else:
                        new_args.append(args[i])
            return old_func(*new_args, **kwargs)

        return new_func

    return input_converter_wrapper


@input_converter(apply_to=("img1", "img2"))
def psnr(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    img1, img2 = img1.astype(np.float32), img2.astype(np.float32)
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    mse_value = np.mean((img1 - img2) ** 2)
    if mse_value == 0:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse_value))


def _ssim(img1, img2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean()


@input_converter(apply_to=("img1", "img2"))
def ssim(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    ssims = [_ssim(img1[..., i], img2[..., i]) for i in range(img1.shape[2])]
    return float(np.array(ssims).mean())


@input_converter(apply_to=("img1", "img2"))
def nrms(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    if float(img1.max()) - float(img1.min()) == 0.0:
        return 0.05

    nrmse_value = normalized_root_mse(
        img1.flatten(), img2.flatten(), normalization="min-max"
    )
    if math.isinf(nrmse_value) or math.isnan(nrmse_value):
        return 0.05
    return float(nrmse_value)


@input_converter(apply_to=("img1", "img2"))
def nrms_design_with_violations(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    if not img1.any() or float(img1.max()) - float(img1.min()) == 0.0:
        return float("nan")
    val = float(
        normalized_root_mse(img1.flatten(), img2.flatten(), normalization="min-max")
    )
    return float("nan") if math.isinf(val) else val


@input_converter(apply_to=("img1", "img2"))
def nrms_nonzero(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    if not img1.any():
        return float("nan")
    denom = float(img1.max()) - float(img1.min())
    if denom == 0.0:
        return float("nan")
    nonzero = img1 > 0
    rmse_value = np.sqrt(mean_squared_error(img1[nonzero], img2[nonzero]))
    return float(rmse_value / denom)


@input_converter(apply_to=("img1", "img2"))
def mae(img1, img2, crop_border=0, label_scale=1.0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    mae_value = mean_absolute_error(
        img1.flatten().astype(np.float64), img2.flatten().astype(np.float64)
    )
    return float(mae_value / 255.0 * label_scale)


@input_converter(apply_to=("img1", "img2"))
def mae_design_with_violations(img1, img2, crop_border=0, label_scale=1.0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    if not img1.any():
        return float("nan")
    mae_value = mean_absolute_error(
        img1.flatten().astype(np.float64), img2.flatten().astype(np.float64)
    )
    return float(mae_value / 255.0 * label_scale)


@input_converter(apply_to=("img1", "img2"))
def mae_nonzero(img1, img2, crop_border=0, label_scale=1.0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    if not img1.any():
        return float("nan")
    nonzero = img1 > 0
    mae_value = mean_absolute_error(
        img1[nonzero].astype(np.float64), img2[nonzero].astype(np.float64)
    )
    return float(mae_value / 255.0 * label_scale)


def get_histogram(img):
    counts = np.bincount(img.ravel().astype(np.int64), minlength=256)[:256]
    return counts.astype(np.float64) / float(img.size)


def normalize_exposure(img):
    img = img.astype(np.int64)
    hist = get_histogram(img)
    cdf = np.cumsum(hist)
    sk = np.uint8(255 * cdf)
    return sk[img].astype(np.int64)


@input_converter(apply_to=("img1", "img2"))
def emd(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f"Image shapes are different: {img1.shape}, {img2.shape}."
    )
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]
    img1 = normalize_exposure(np.squeeze(img1, axis=2))
    img2 = normalize_exposure(np.squeeze(img2, axis=2))
    return float(wasserstein_distance(get_histogram(img1), get_histogram(img2)))


def tpr(tp, fn):
    return tp / (tp + fn)


def fpr(fp, tn):
    return fp / (fp + tn)


def precision(tp, fp):
    return tp / (tp + fp)


def compute_binary_metrics_from_counts(
    tn: float, fp: float, fn: float, tp: float
) -> Dict[str, float]:
    """URoute Table II binary metrics (Eqs. 20-23) with safe zero-division."""
    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    tpr_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr_v = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1_denom = 2.0 * tp + fp + fn
    f1 = (2.0 * tp) / f1_denom if f1_denom > 0 else 0.0
    return {
        "acc": float(acc),
        "precision": float(prec),
        "tpr": float(tpr_v),
        "fpr": float(fpr_v),
        "f1": float(f1),
    }


def calculate_all(csv_path):
    tpr_sum_list = []
    fpr_sum_list = []
    precision_sum_list = []
    threshold_remain_list = []
    num = 0
    tpr_sum = 0.0
    fpr_sum = 0.0
    precision_sum = 0.0

    with open(csv_path, "r", encoding="utf-8") as csv_file:
        first_flag = False
        for line in csv_file:
            line = line.strip()
            if not line:
                continue
            threshold, idx, tn, fp, fn, tp = line.split(",")
            if threshold not in threshold_remain_list:
                if first_flag and num != 0:
                    tpr_sum_list.append(tpr_sum / num)
                    fpr_sum_list.append(fpr_sum / num)
                    precision_sum_list.append(precision_sum / num)
                threshold_remain_list.append(threshold)
                tpr_sum = 0.0
                fpr_sum = 0.0
                precision_sum = 0.0
                num = 0
                first_flag = True

            tn_i, fp_i, fn_i, tp_i = int(tn), int(fp), int(fn), int(tp)
            if fp_i == 0 and tn_i == 0:
                continue
            if tp_i == 0 and fn_i == 0:
                continue
            if tp_i == 0 and fp_i == 0:
                continue
            tpr_sum += tpr(tp_i, fn_i)
            fpr_sum += fpr(fp_i, tn_i)
            precision_sum += precision(tp_i, fp_i)
            num += 1

    if num != 0:
        tpr_sum_list.append(tpr_sum / num)
        fpr_sum_list.append(fpr_sum / num)
        precision_sum_list.append(precision_sum / num)

    return tpr_sum_list, fpr_sum_list, precision_sum_list


def calculated_score(
    threshold_idx=None,
    temp_path=None,
    label_path=None,
    save_path=None,
    threshold_label=None,
    preds=None,
):
    out_csv = osp.join(temp_path, f"tpr_fpr_{threshold_idx}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as file:
        f_csv = csv.writer(file, delimiter=",")
        for idx, pred in enumerate(preds):
            target_test = np.load(osp.join(label_path, pred)).reshape(-1)
            target_prob = np.load(osp.join(save_path, "test_result", pred)).reshape(-1)

            target_bin = (target_test >= threshold_label).astype(np.uint8)
            pred_bin = (target_prob >= threshold_idx).astype(np.uint8)

            n_pix = int(target_bin.size)
            if np.sum(pred_bin == 0) == 0 and np.sum(target_bin == 0) == 0:
                tp, tn, fn, fp = n_pix, 0, 0, 0
            elif np.sum(pred_bin == 1) == 0 and np.sum(target_bin == 1) == 0:
                tn, tp, fn, fp = n_pix, 0, 0, 0
            else:
                tn, fp, fn, tp = confusion_matrix(
                    target_bin, pred_bin, labels=[0, 1]
                ).ravel()

            f_csv.writerow([str(threshold_idx), str(idx), str(tn), str(fp), str(fn), str(tp)])


def multi_process_score(
    out_name="roc_prc.csv",
    threshold=0.0,
    label_path=None,
    save_path=None,
    preds_ordered: Optional[List[str]] = None,
):
    save_path_abs = osp.abspath(save_path)
    uid = uuid.uuid4().hex
    temp_path = tempfile.mkdtemp(prefix=f"uroute_roc_{uid}_")

    if preds_ordered is not None:
        preds = list(preds_ordered)
    else:
        preds = sorted(
            p.name for p in pathlib.Path(save_path_abs, "test_result").rglob("*.npy")
        )
    if not preds:
        shutil.rmtree(temp_path, ignore_errors=True)
        raise FileNotFoundError(
            f"No prediction .npy files found under {osp.join(save_path_abs, 'test_result')}"
        )

    threshold_list = np.linspace(0, 1, endpoint=False, num=200)
    num_workers = max(1, min(os.cpu_count() or 1, 8))

    try:
        fn = partial(
            calculated_score,
            temp_path=temp_path,
            label_path=label_path,
            save_path=save_path_abs,
            threshold_label=threshold,
            preds=preds,
        )
        if num_workers == 1:
            for thr in threshold_list:
                fn(thr)
        else:
            with mul.Pool(num_workers) as pool:
                pool.map(fn, threshold_list)

        merged_tmp = osp.join(temp_path, out_name)
        with open(merged_tmp, "w", encoding="utf-8") as fout:
            for thr in threshold_list:
                part_path = osp.join(temp_path, f"tpr_fpr_{thr}.csv")
                with open(part_path, "r", encoding="utf-8") as fin:
                    shutil.copyfileobj(fin, fout)

        os.makedirs(save_path_abs, exist_ok=True)
        dst_csv = osp.join(save_path_abs, out_name)
        shutil.copy2(merged_tmp, dst_csv)
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)

    return preds


def get_sorted_list(x_list, y_list):
    xs = []
    ys = []
    for x, y in zip(x_list, y_list):
        if x not in xs:
            xs.append(x)
            ys.append(y)
    if not xs:
        return [], []
    xs.reverse()
    ys.reverse()
    xs_sorted, ys_sorted = zip(*sorted(zip(xs, ys)))
    return list(xs_sorted), list(ys_sorted)


def _compute_auc_prc_from_lists(tpr_sum_list, fpr_sum_list, precision_sum_list) -> Tuple[float, float]:
    fpr_list, tpr_list = get_sorted_list(fpr_sum_list, tpr_sum_list)
    if not fpr_list:
        return 0.0, 0.0

    fpr_ext = fpr_list + [1.0]
    tpr_ext = tpr_list + [1.0]
    roc_auc = 0.0
    for i in range(len(tpr_ext) - 1):
        roc_auc += (tpr_ext[i] + tpr_ext[i + 1]) * (fpr_ext[i + 1] - fpr_ext[i]) / 2.0

    rec_list, p_list = get_sorted_list(tpr_sum_list, precision_sum_list)
    if len(rec_list) >= 4:
        x_smooth = np.linspace(0, 1, 25)
        y_smooth = make_interp_spline(rec_list, p_list, k=3)(x_smooth)
        prc_auc = float(
            sum(
                (y_smooth[i] + y_smooth[i + 1]) * (x_smooth[i + 1] - x_smooth[i]) / 2.0
                for i in range(len(y_smooth) - 1)
            )
        )
    elif len(rec_list) >= 2:
        prc_auc = float(
            sum(
                (p_list[i] + p_list[i + 1]) * (rec_list[i + 1] - rec_list[i]) / 2.0
                for i in range(len(rec_list) - 1)
            )
        )
    else:
        prc_auc = 0.0

    return float(roc_auc), float(prc_auc)


def roc_prc(save_path):
    csv_path = osp.join(osp.abspath(save_path), "roc_prc.csv")
    tpr_sum_list, fpr_sum_list, precision_sum_list = calculate_all(csv_path)
    return _compute_auc_prc_from_lists(tpr_sum_list, fpr_sum_list, precision_sum_list)


def _compute_df_curve_metrics(df: pd.DataFrame) -> Tuple[float, float]:
    no_negatives = (df["fp"] == 0) & (df["tn"] == 0)
    no_positives = (df["tp"] == 0) & (df["fn"] == 0)
    no_pred_positives = (df["tp"] == 0) & (df["fp"] == 0)
    valid = df[~(no_negatives | no_positives | no_pred_positives)].copy()
    if valid.empty:
        return 0.0, 0.0

    valid["tpr"] = valid["tp"] / (valid["tp"] + valid["fn"])
    valid["fpr"] = valid["fp"] / (valid["fp"] + valid["tn"])
    valid["prec"] = valid["tp"] / (valid["tp"] + valid["fp"])
    grouped = valid.groupby("threshold", sort=False)[["tpr", "fpr", "prec"]].mean()
    return _compute_auc_prc_from_lists(
        grouped["tpr"].tolist(), grouped["fpr"].tolist(), grouped["prec"].tolist()
    )


def summarize_roc_prc_csv(
    csv_path: str,
    threshold: float,
    pred_designs: Optional[Dict[int, str]] = None,
) -> dict:
    """Summarize ``roc_prc.csv`` with both drc_prediction and URoute @threshold metrics.

    Args:
        csv_path: Path to ``roc_prc.csv`` (headerless ``threshold,id,tn,fp,fn,tp``).
        threshold: Discriminant threshold for single-threshold URoute Table II metrics.
        pred_designs: Optional mapping ``{id: design_name}`` for per-design summaries.
    """
    df = pd.read_csv(
        csv_path, header=None, names=["threshold", "id", "tn", "fp", "fn", "tp"]
    )
    for col in ("tn", "fp", "fn", "tp", "id"):
        df[col] = df[col].astype(np.int64)
    df["threshold"] = df["threshold"].astype(np.float64)

    # 1) Exact drc_prediction/test.py filtered aggregate across all thresholds
    no_negatives = (df["fp"] == 0) & (df["tn"] == 0)
    no_positives = (df["tp"] == 0) & (df["fn"] == 0)
    no_pred_positives = (df["tp"] == 0) & (df["fp"] == 0)
    valid = df[~(no_negatives | no_positives | no_pred_positives)].copy()
    valid["pos"] = valid["tp"] + valid["fn"]
    valid["neg"] = valid["fp"] + valid["tn"]
    valid = valid[(valid["pos"] > 0) & (valid["neg"] > 0)].copy()

    if not valid.empty:
        valid["tpr"] = valid["tp"] / valid["pos"]
        valid["fpr"] = valid["fp"] / valid["neg"]
        macro = valid.groupby("threshold")[["fpr", "tpr"]].mean()
        macro_fpr = macro["fpr"].tolist()
        macro_tpr = macro["tpr"].tolist()
        tp_sum = float(valid["tp"].sum())
        tn_sum = float(valid["tn"].sum())
        fp_sum = float(valid["fp"].sum())
        fn_sum = float(valid["fn"].sum())
    else:
        macro_fpr, macro_tpr = [], []
        tp_sum = tn_sum = fp_sum = fn_sum = 0.0

    drc_agg = compute_binary_metrics_from_counts(tn_sum, fp_sum, fn_sum, tp_sum)

    # 2) URoute Table II single-threshold metrics at nearest grid point to `threshold`
    unique_thrs = np.sort(df["threshold"].unique())
    selected_thr = float(unique_thrs[np.argmin(np.abs(unique_thrs - threshold))])
    thr_df = df[np.isclose(df["threshold"], selected_thr)]
    thr_metrics = compute_binary_metrics_from_counts(
        float(thr_df["tn"].sum()),
        float(thr_df["fp"].sum()),
        float(thr_df["fn"].sum()),
        float(thr_df["tp"].sum()),
    )

    result = {
        "drc_accuracy": drc_agg["acc"],
        "drc_precision": drc_agg["precision"],
        "tp": tp_sum,
        "tn": tn_sum,
        "fp": fp_sum,
        "fn": fn_sum,
        "macro_fpr": macro_fpr,
        "macro_tpr": macro_tpr,
        "selected_threshold": selected_thr,
        "acc_thr": thr_metrics["acc"],
        "precision_thr": thr_metrics["precision"],
        "tpr_thr": thr_metrics["tpr"],
        "fpr_thr": thr_metrics["fpr"],
        "f1_thr": thr_metrics["f1"],
        "per_design": {},
    }

    # 3) Per-design ROC/PRC + @threshold breakdown
    if pred_designs:
        id_to_design = pd.DataFrame(
            [(int(k), v) for k, v in pred_designs.items()], columns=["id", "design"]
        )
        merged = df.merge(id_to_design, on="id", how="inner")
        for design, g in merged.groupby("design", sort=True):
            auc_d, prc_d = _compute_df_curve_metrics(g)
            g_thr = g[np.isclose(g["threshold"], selected_thr)]
            m_d = compute_binary_metrics_from_counts(
                float(g_thr["tn"].sum()),
                float(g_thr["fp"].sum()),
                float(g_thr["fn"].sum()),
                float(g_thr["tp"].sum()),
            )
            result["per_design"][design] = {
                "auc_roc": auc_d,
                "prc": prc_d,
                "acc_thr": m_d["acc"],
                "precision_thr": m_d["precision"],
                "tpr_thr": m_d["tpr"],
                "fpr_thr": m_d["fpr"],
                "f1_thr": m_d["f1"],
            }

    return result


def tensor2img(tensor, out_type=np.uint8, min_max=(0, 1)):
    if not (
        torch.is_tensor(tensor)
        or (isinstance(tensor, list) and all(torch.is_tensor(t) for t in tensor))
    ):
        raise TypeError(f"tensor or list of tensors expected, got {type(tensor)}")

    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).squeeze(0)
        _tensor = _tensor.float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])
        n_dim = _tensor.dim()

        if n_dim == 3:
            img_np = np.transpose(_tensor.numpy(), (2, 0, 1))
        elif n_dim == 2:
            img_np = _tensor.numpy()[..., None]
        else:
            raise ValueError(
                f"Only support 4D, 3D or 2D tensor. But received dimension: {n_dim}"
            )
        if out_type == np.uint8:
            img_np = (img_np * 255.0).round()
        result.append(img_np.astype(out_type))
    return result[0] if len(result) == 1 else result


def build_metric(metric_name):
    return metrics.__dict__[metric_name.lower()]


def build_roc_prc_metric(
    threshold=None,
    dataroot=None,
    ann_file=None,
    save_path=None,
    preds_ordered: Optional[List[str]] = None,
    **kwargs,
):
    if not ann_file:
        raise FileExistsError("ann_file is required for build_roc_prc_metric")
    with open(ann_file, "r", encoding="utf-8") as fin:
        label = None
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            label = parts[1].strip() if len(parts) == 2 else parts[-1].strip()
            break
    if label is None:
        raise ValueError(f"Empty annotation file: {ann_file!r}")

    label_subdir = label.split("/")[0]
    label_path = osp.join(dataroot, label_subdir) if dataroot else label_subdir
    print(f"===> Computing ROC/PRC against labels in {label_path}")

    multi_process_score(
        out_name="roc_prc.csv",
        threshold=threshold,
        label_path=label_path,
        save_path=save_path,
        preds_ordered=preds_ordered,
    )
    return roc_prc(save_path)
