# Copyright 2022 CircuitNet. All rights reserved.

from functools import wraps
from inspect import getfullargspec
import pathlib
import os
import os.path as osp
import cv2
import numpy as np
import torch
import multiprocessing as mul
import uuid
import psutil
import time
import csv
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix, mean_absolute_error
from scipy.interpolate import make_interp_spline
from functools import partial

from scipy.stats import wasserstein_distance
from skimage.metrics import normalized_root_mse, mean_squared_error
import math
import utils.metrics as metrics

__all__ = ['psnr', 'ssim', 'nrms', 'emd',
           'nrms_design_with_violations', 'nrms_nonzero',
           'mae', 'mae_design_with_violations', 'mae_nonzero']

def mkdir_or_exist(dir_name, mode=0o777):
    if dir_name == '':
        return
    dir_name = osp.expanduser(dir_name)
    os.makedirs(dir_name, mode=mode, exist_ok=True)


def input_converter(apply_to=None):
    def input_converter_wrapper(old_func):
        @wraps(old_func)
        def new_func(*args, **kwargs):
            args_info = getfullargspec(old_func)
            args_to_cast = args_info.args if apply_to is None else apply_to
            new_args = []
            if args:
                arg_names = args_info.args[:len(args)]
                for i, arg_name in enumerate(arg_names):
                    if arg_name in args_to_cast:
                        new_args.append(tensor2img(args[i]))
                    else:
                        new_args.append(args[i])

            return old_func(*new_args, **kwargs)
        return new_func

    return input_converter_wrapper


@input_converter(apply_to=('img1', 'img2'))
def psnr(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    img1, img2 = img1.astype(np.float32), img2.astype(np.float32)
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    mse_value = np.mean((img1 - img2)**2)
    if mse_value == 0:
        return float('inf')
    return 20. * np.log10(255. / np.sqrt(mse_value))


def _ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


@input_converter(apply_to=('img1', 'img2'))
def ssim(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    ssims = []
    for i in range(img1.shape[2]):
        ssims.append(_ssim(img1[..., i], img2[..., i]))
    return np.array(ssims).mean()


@input_converter(apply_to=('img1', 'img2'))
def nrms(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    nrmse_value = normalized_root_mse(img1.flatten(), img2.flatten(),normalization='min-max')
    if math.isinf(nrmse_value):
        return 0.05
    return nrmse_value


# DRC variants: img1 is the label. The *_design_with_violations / *_nonzero ones
# return NaN when the label has no violation. mae* map the uint8 images back to
# label units (/ 255), then multiply by label_scale (200 -> DRC violations/cell).
@input_converter(apply_to=('img1', 'img2'))
def nrms_design_with_violations(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    if not img1.any():
        return float('nan')
    return normalized_root_mse(img1.flatten(), img2.flatten(), normalization='min-max')


@input_converter(apply_to=('img1', 'img2'))
def nrms_nonzero(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    if not img1.any():
        return float('nan')
    nonzero = img1 > 0
    rmse_value = np.sqrt(mean_squared_error(img1[nonzero], img2[nonzero]))
    return rmse_value / (float(img1.max()) - float(img1.min()))



# sklearn keeps the uint8 dtype, so the maps are cast to float first:
# pred - label would otherwise wrap around.
@input_converter(apply_to=('img1', 'img2'))
def mae(img1, img2, crop_border=0, label_scale=1.):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    mae_value = mean_absolute_error(img1.flatten().astype(np.float64), img2.flatten().astype(np.float64))
    return mae_value / 255. * label_scale


@input_converter(apply_to=('img1', 'img2'))
def mae_design_with_violations(img1, img2, crop_border=0, label_scale=1.):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    if not img1.any():
        return float('nan')
    mae_value = mean_absolute_error(img1.flatten().astype(np.float64), img2.flatten().astype(np.float64))
    return mae_value / 255. * label_scale


@input_converter(apply_to=('img1', 'img2'))
def mae_nonzero(img1, img2, crop_border=0, label_scale=1.):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    if not img1.any():
        return float('nan')
    nonzero = img1 > 0
    mae_value = mean_absolute_error(img1[nonzero].astype(np.float64), img2[nonzero].astype(np.float64))
    return mae_value / 255. * label_scale



def get_histogram(img):
    h, w = img.shape
    hist = [0.0] * 256
    for i in range(h):
        for j in range(w):
            hist[img[i, j]] += 1
    return np.array(hist) / float(h * w)


def normalize_exposure(img):
    img = img.astype(int)
    hist = get_histogram(img)
    cdf = np.array([sum(hist[:i+1]) for i in range(len(hist))])
    sk = np.uint8(255 * cdf)
    height, width = img.shape
    normalized = np.zeros_like(img)
    for i in range(0, height):
        for j in range(0, width):
            normalized[i, j] = sk[img[i, j]]
    return normalized.astype(int)


@input_converter(apply_to=('img1', 'img2'))
def emd(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    # change here
    img1 = normalize_exposure(np.squeeze(img1, axis = 2))
    img2 = normalize_exposure(np.squeeze(img2, axis = 2))
    hist_1 = get_histogram(img1)
    hist_2 = get_histogram(img2)

    emd_value = wasserstein_distance(hist_1, hist_2)
    return emd_value

def tpr(tp, fn):
    return tp/(tp+fn)

def fpr(fp, tn):
    return fp/(fp+tn)

def precision(tp, fp):
    return tp/(tp+fp)

def calculate_all(csv_path):
    tpr_sum_List = []
    fpr_sum_List = []
    precision_sum_List = []
    threshold_remain_list = []
    num = 0
    tpr_sum = 0
    fpr_sum = 0 
    precision_sum = 0

    csv_file = open(os.path.join(csv_path), 'r')

    first_flag = False
    for line in csv_file:
        threshold, idx, tn, fp, fn, tp = line.strip().split(',')
        if threshold not in threshold_remain_list:
            if first_flag:
                if num !=0:
                    tpr_sum_List.append(tpr_sum/num)
                    fpr_sum_List.append(fpr_sum/num)
                    precision_sum_List.append(precision_sum/num)
            threshold_remain_list.append(threshold)
            tpr_sum = 0
            fpr_sum = 0
            precision_sum = 0
            num = 0
            first_flag = True

        if int(fp)==0 and int(tn)==0:
            continue
        elif int(tp)==0 and int(fn)==0:
            continue
        elif int(tp)==0 and int(fp)==0:
            continue
        else:
            tpr_sum += tpr(int(tp), int(fn))
            fpr_sum += fpr(int(fp), int(tn))
            precision_sum += precision(int(tp), int(fp))
            num += 1
    if num !=0:
        tpr_sum_List.append(tpr_sum/num)
        fpr_sum_List.append(fpr_sum/num)
        precision_sum_List.append(precision_sum/num)
        

    return tpr_sum_List, fpr_sum_List, precision_sum_List


def calculated_score(threshold_idx=None, 
                     temp_path=None, 
                     label_path=None,
                     save_path=None,
                     threshold_label=None, 
                     preds=None):
    file = open(os.path.join(temp_path, f'tpr_fpr_{threshold_idx}.csv'),'w')
    f_csv = csv.writer(file, delimiter=',')
    for idx, pred in enumerate(preds):
        target_test = np.load(os.path.join(label_path, pred)).reshape(-1)
        target_probabilities = np.load(os.path.join(save_path, 'test_result', pred)).reshape(-1)

        target_test[target_test>=threshold_label] = 1
        target_test[target_test<threshold_label] = 0

        target_probabilities[target_probabilities>=threshold_idx] = 1
        target_probabilities[target_probabilities<threshold_idx] = 0

        if np.sum(target_probabilities == 0)==0 and np.sum(target_test == 0)==0:
            tp = 256*256
            tn, fn, fp = 0,0,0
        elif np.sum(target_probabilities == 1)==0 and np.sum(target_test == 1)==0:
            tn = 256*256
            tp, fn, fp = 0,0,0
        else:
            tn, fp, fn, tp = confusion_matrix(target_test, target_probabilities).ravel()

        f_csv.writerow([str(threshold_idx)]+[str(i) for i in [idx, tn, fp, fn, tp]])

    # f_csv.writerow([str(threshold_idx)]+[str(i) for i in [1, 2, 3, 4, 5]]) # only for test

    print(f'{threshold_idx}-done')

def multi_process_score(out_name=None, threshold=0.0, label_path=None, save_path=None):
    uid = str(uuid.uuid4())
    suid = ''.join(uid.split('-'))
    temp_path = f'./{suid}'

    psutil.cpu_percent(None)
    time.sleep(0.5)
    # sys.exit(0)
    pool = mul.Pool(int(mul.cpu_count()*(1-psutil.cpu_percent(None)/100.0)))
    # pool = mul.Pool(1)

    preds = [str(p).split('/')[-1] for p in pathlib.Path(save_path, "test_result").rglob("*.npy")] 
    preds = [v for v in preds]

    if not os.path.exists(temp_path):
        os.makedirs(temp_path)

    threshold_list = np.linspace(0, 1, endpoint=False, num=200)
    
    calculated_score_parital = partial(calculated_score, temp_path=temp_path, 
                                        label_path=label_path, save_path=save_path, threshold_label=threshold, preds=preds)
    rel = pool.map(calculated_score_parital, threshold_list)
    
    print(f'{suid}')

    for list_i in threshold_list:
        fr=open(os.path.join(temp_path, f'tpr_fpr_{list_i}.csv'), 'r').read()
        with open(os.path.join(temp_path, f'{out_name}'), 'a') as f:
            f.write(fr)
        f.close()

    # if not os.path.exists(os.path.join(os.getcwd(), 'out')):
    #     os.makedirs(os.path.join(os.getcwd(), 'out'))

    # print('copying')
    # os.system('cp {} {}'.format(os.path.join(temp_path, f'{out_name}'), os.path.join(os.path.join(os.getcwd(), 'out'), f'{out_name}')))

    print('copying')
    os.system('cp {} {}'.format(os.path.join(temp_path, f'{out_name}'), os.path.join(os.path.join(os.getcwd(), save_path), f'{out_name}')))
    
    print('remove temp files')
    os.system(f'rm -rf {temp_path}')

def get_sorted_list(fpr_sum_List,tpr_sum_List):
    fpr_list = []
    tpr_list = []
    for i, j in zip(fpr_sum_List, tpr_sum_List):
        if i not in fpr_list:
            fpr_list.append(i)
            tpr_list.append(j)

    fpr_list.reverse()
    tpr_list.reverse()
    fpr_list, tpr_list = zip(*sorted(zip(fpr_list, tpr_list)))
    return fpr_list, tpr_list


def roc_prc(save_path):
    tpr_sum_List, fpr_sum_List, precision_sum_List = calculate_all(os.path.join(os.getcwd(), save_path, 'roc_prc.csv'))

    fpr_list, tpr_list = get_sorted_list(fpr_sum_List,tpr_sum_List)
    fpr_list = list(fpr_list)
    fpr_list.extend([1])

    tpr_list = list(tpr_list)
    tpr_list.extend([1])

    roc_numerator = 0
    for i in range(len(tpr_list)-1):
        roc_numerator += (tpr_list[i]+tpr_list[i+1])*(fpr_list[i+1]-fpr_list[i])/2

    tpr_list, p_list = get_sorted_list(tpr_sum_List, precision_sum_List)
    x_smooth = np.linspace(0, 1, 25)
    y_smooth = make_interp_spline(tpr_list, p_list, k=3)(x_smooth)

    prc_numerator = 0
    for i in range(len(y_smooth)-1):
        prc_numerator += (y_smooth[i]+y_smooth[i+1])*(x_smooth[i+1]-x_smooth[i])/2

    return roc_numerator, prc_numerator



def tensor2img(tensor, out_type=np.uint8, min_max=(0, 1)):
    if not (torch.is_tensor(tensor) or
            (isinstance(tensor, list)
             and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(
            f'tensor or list of tensors expected, got {type(tensor)}')

    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).squeeze(0)
        _tensor = _tensor.float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])
        n_dim = _tensor.dim()

        if n_dim == 3:
            img_np = _tensor.numpy()
            img_np = np.transpose(img_np[:, :, :], (2, 0, 1))
            # img_np = np.transpose(img_np[[2, 1, 0], :, :], (1, 2, 0))
        elif n_dim == 2:
            img_np = _tensor.numpy()[..., None]
        else:
            raise ValueError('Only support 4D, 3D or 2D tensor. '
                             f'But received with dimension: {n_dim}')
        if out_type == np.uint8:
            img_np = (img_np * 255.0).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    result = result[0] if len(result) == 1 else result
    return result


def build_metric(metric_name):
    return metrics.__dict__[metric_name.lower()]


def build_roc_prc_metric(threshold=None, dataroot=None, ann_file=None, save_path=None, **kwargs):
    if ann_file:
        with open(ann_file, 'r') as fin:
            for line in fin:
                if len(line.strip().split(',')) == 2: 
                    feature, label = line.strip().split(',')
                else:
                    label = line.strip().split(',')[-1]
                break

        label_name = label.split('/')[0]
    else:
        raise FileExistsError
    print(os.path.join(dataroot, label_name))
    multi_process_score(out_name='roc_prc.csv', threshold=threshold, label_path=os.path.join(dataroot, label_name), save_path=os.path.join('.', save_path))
    
    return roc_prc(save_path)


def _binarize_label(y_true, label_threshold):
    if label_threshold > 0:
        return y_true >= label_threshold
    return y_true > 0


def _to_numpy(arr):
    if torch.is_tensor(arr):
        return arr.detach().float().cpu().numpy()
    return np.asarray(arr, dtype=np.float32)


def _to_metric_tensor(arr):
    t = arr.detach().float().cpu() if torch.is_tensor(arr) else torch.as_tensor(arr, dtype=torch.float32)
    while t.dim() < 4:
        t = t.unsqueeze(0)
    return t


def _confusion_rates(tp, fp, tn, fn):
    total = tp + fp + tn + fn
    acc = float((tp + tn) / total) if total > 0 else float('nan')
    pos = tp + fn
    tpr_val = float(tp / pos) if pos > 0 else float('nan')
    f1_denom = 2 * tp + fp + fn
    f1_val = float((2 * tp) / f1_denom) if f1_denom > 0 else float('nan')
    return acc, tpr_val, f1_val


def _pooled_auc_from_hist(pos_hist, neg_hist):
    pos_total = float(pos_hist.sum())
    neg_total = float(neg_hist.sum())
    if pos_total <= 0.0 or neg_total <= 0.0:
        return float('nan')
    # Traverse thresholds from highest score to lowest score
    tp = np.cumsum(pos_hist[::-1])
    fp = np.cumsum(neg_hist[::-1])
    tpr_curve = np.concatenate(([0.0], tp / pos_total))
    fpr_curve = np.concatenate(([0.0], fp / neg_total))
    return float(
        np.sum(0.5 * (tpr_curve[1:] + tpr_curve[:-1]) * (fpr_curve[1:] - fpr_curve[:-1]))
    )


def calibrate_binarization_threshold(preds_and_targets_iter, label_threshold=0.1, num_thresholds=200):
    """Stream over validation/calibration pairs to find the F1-maximizing threshold.

    Uses O(num_thresholds) memory regardless of dataset size.

    Args:
        preds_and_targets_iter: Iterable yielding ``(target, pred)`` or ``(target, pred, task_key)``.
        label_threshold: Ground-truth DRC binarization threshold (uses ``> 0`` if ``<= 0``).
        num_thresholds: Number of evenly spaced thresholds in ``[0, 1]``.

    Returns:
        ``(best_threshold, best_f1)``
    """
    num_thresholds = int(num_thresholds)
    thresholds = np.linspace(0.0, 1.0, num_thresholds, dtype=np.float64)
    # bin k counts scores in [thresholds[k-1], thresholds[k]) with bin 0 < t_0 and bin K >= t_{K-1}
    pos_hist = np.zeros(num_thresholds + 1, dtype=np.int64)
    neg_hist = np.zeros(num_thresholds + 1, dtype=np.int64)
    n_samples = 0

    for item in preds_and_targets_iter:
        target, pred = item[0], item[1]
        y_true = _to_numpy(target).reshape(-1)
        y_pred = np.clip(_to_numpy(pred).reshape(-1), 0.0, 1.0)
        y_bin = _binarize_label(y_true, label_threshold)

        bins = np.searchsorted(thresholds, y_pred, side='right')
        if y_bin.any():
            pos_hist += np.bincount(bins[y_bin], minlength=num_thresholds + 1)
        if (~y_bin).any():
            neg_hist += np.bincount(bins[~y_bin], minlength=num_thresholds + 1)
        n_samples += 1

    if n_samples == 0 or pos_hist.sum() == 0:
        return 0.5, 0.0

    # Counts with score >= thresholds[i] correspond to bins [i + 1, ..., num_thresholds]
    tp = np.cumsum(pos_hist[1:][::-1])[::-1]
    fp = np.cumsum(neg_hist[1:][::-1])[::-1]
    total_pos = int(pos_hist.sum())
    fn = total_pos - tp

    denom = 2 * tp + fp + fn
    f1_scores = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 0.0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def compute_uroute_drc_metrics(
    preds_and_targets_iter,
    pred_threshold=0.5,
    label_threshold=0.1,
    auc_hist_bins=4096,
):
    """Compute URoute DRC evaluation metrics: AUC, ACC, TPR, F1, NRMS, SSIM.

    Args:
        preds_and_targets_iter: Iterable yielding ``(target, pred, task_key)``.
        pred_threshold: Binarization threshold applied to continuous predictions.
        label_threshold: Ground-truth DRC binarization threshold (uses ``> 0`` if ``<= 0``).
        auc_hist_bins: Number of histogram bins used for streaming pooled ROC-AUC.

    Returns:
        Dictionary with global metrics, counts, and per-task breakdowns.
    """
    global_tp = global_fp = global_tn = global_fn = 0
    global_nrms_sum = 0.0
    global_nrms_n = 0
    global_ssim_sum = 0.0
    global_ssim_n = 0
    global_auc_sum = 0.0
    global_auc_n = 0
    global_pos_hist = np.zeros(auc_hist_bins, dtype=np.int64)
    global_neg_hist = np.zeros(auc_hist_bins, dtype=np.int64)

    per_task_acc = {}

    def _get_task_state(tk):
        if tk not in per_task_acc:
            per_task_acc[tk] = {
                'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0,
                'n_samples': 0,
                'nrms_sum': 0.0, 'nrms_n': 0,
                'ssim_sum': 0.0, 'ssim_n': 0,
                'auc_sum': 0.0, 'auc_n': 0,
                'pos_hist': np.zeros(auc_hist_bins, dtype=np.int64),
                'neg_hist': np.zeros(auc_hist_bins, dtype=np.int64),
            }
        return per_task_acc[tk]

    n_samples = 0
    hist_edges = (0.0, 1.0)

    for item in preds_and_targets_iter:
        if len(item) >= 3:
            target, pred, task_key = item[0], item[1], str(item[2])
        else:
            target, pred = item[0], item[1]
            task_key = 'all'

        t_tensor = _to_metric_tensor(target)
        p_tensor = _to_metric_tensor(pred)
        nrms_val = float(nrms(t_tensor, p_tensor))
        ssim_val = float(ssim(t_tensor, p_tensor))

        y_true = _to_numpy(target).reshape(-1)
        y_pred = np.clip(_to_numpy(pred).reshape(-1), 0.0, 1.0)
        y_bin = _binarize_label(y_true, label_threshold)
        y_hat = y_pred >= pred_threshold

        tp = int(np.sum(y_hat & y_bin))
        fp = int(np.sum(y_hat & ~y_bin))
        tn = int(np.sum(~y_hat & ~y_bin))
        fn = int(np.sum(~y_hat & y_bin))

        st = _get_task_state(task_key)
        st['tp'] += tp
        st['fp'] += fp
        st['tn'] += tn
        st['fn'] += fn
        st['n_samples'] += 1
        global_tp += tp
        global_fp += fp
        global_tn += tn
        global_fn += fn
        n_samples += 1

        if not np.isnan(nrms_val):
            global_nrms_sum += nrms_val
            global_nrms_n += 1
            st['nrms_sum'] += nrms_val
            st['nrms_n'] += 1

        if not np.isnan(ssim_val):
            global_ssim_sum += ssim_val
            global_ssim_n += 1
            st['ssim_sum'] += ssim_val
            st['ssim_n'] += 1

        has_pos = bool(y_bin.any())
        has_neg = bool((~y_bin).any())
        if has_pos and has_neg:
            auc_val = float(roc_auc_score(y_bin, y_pred))
            global_auc_sum += auc_val
            global_auc_n += 1
            st['auc_sum'] += auc_val
            st['auc_n'] += 1

        if has_pos:
            h_pos, _ = np.histogram(y_pred[y_bin], bins=auc_hist_bins, range=hist_edges)
            global_pos_hist += h_pos
            st['pos_hist'] += h_pos
        if has_neg:
            h_neg, _ = np.histogram(y_pred[~y_bin], bins=auc_hist_bins, range=hist_edges)
            global_neg_hist += h_neg
            st['neg_hist'] += h_neg

    g_acc, g_tpr, g_f1 = _confusion_rates(global_tp, global_fp, global_tn, global_fn)
    g_auc_pooled = _pooled_auc_from_hist(global_pos_hist, global_neg_hist)

    per_task_out = {}
    for tk, st in sorted(per_task_acc.items()):
        t_acc, t_tpr, t_f1 = _confusion_rates(st['tp'], st['fp'], st['tn'], st['fn'])
        per_task_out[tk] = {
            'n_samples': st['n_samples'],
            'n_auc_valid': st['auc_n'],
            'AUC': float(st['auc_sum'] / st['auc_n']) if st['auc_n'] > 0 else float('nan'),
            'AUC_pooled': _pooled_auc_from_hist(st['pos_hist'], st['neg_hist']),
            'ACC': t_acc,
            'TPR': t_tpr,
            'F1': t_f1,
            'NRMS': float(st['nrms_sum'] / st['nrms_n']) if st['nrms_n'] > 0 else float('nan'),
            'SSIM': float(st['ssim_sum'] / st['ssim_n']) if st['ssim_n'] > 0 else float('nan'),
            'confusion': {'tp': st['tp'], 'fp': st['fp'], 'tn': st['tn'], 'fn': st['fn']},
        }

    return {
        'n_samples': n_samples,
        'n_auc_valid': global_auc_n,
        'pred_threshold': float(pred_threshold),
        'label_threshold': float(label_threshold),
        'AUC': float(global_auc_sum / global_auc_n) if global_auc_n > 0 else float('nan'),
        'AUC_pooled': g_auc_pooled,
        'ACC': g_acc,
        'TPR': g_tpr,
        'F1': g_f1,
        'NRMS': float(global_nrms_sum / global_nrms_n) if global_nrms_n > 0 else float('nan'),
        'SSIM': float(global_ssim_sum / global_ssim_n) if global_ssim_n > 0 else float('nan'),
        'confusion': {'tp': global_tp, 'fp': global_fp, 'tn': global_tn, 'fn': global_fn},
        'per_task': per_task_out,
    }