# RouteNet DRC Test Pipeline (Full Test Set, Standard Forward)

Self-contained **Hydra + Aim** test pipeline for evaluating a trained **RouteNet** / **RouteNetGroupNorm** `.pth` checkpoint in a **single standard forward pass** over the entire CircuitNet DRC test set (one flat `DataLoader`, streaming multi-threshold metrics matching `uroute/src/utils/metrics.py` and `drc_prediction/test.py`, constant RAM usage).

## Structure

```text
test_routenet/
├── conf/
│   ├── config.yaml                 # Root Hydra config (seed, gpu_id, device, paths)
│   ├── dataset/circuitnet_drc.yaml # data_root, optional ann_file, test_designs, normalize_label
│   ├── model/routenet.yaml         # model_type (RouteNetGroupNorm / RouteNet), in_channels=9
│   ├── test/default.yaml           # checkpoint_path, batch_size, gt_threshold, num_pred_thresholds, save_json, log_interval
│   └── aim/default.yaml            # Aim repo, experiment, ROC/CM/qualitative flags
├── src/
│   ├── datasets/circuitnet_drc.py  # Flat Dataset (CSV ann_file or directory scan with optional design filter)
│   ├── models/
│   │   ├── routenet.py             # BatchNorm RouteNet (from drc_prediction)
│   │   └── routenet_groupnorm.py   # GroupNorm RouteNetGroupNorm (from drc_prediction)
│   ├── engine/evaluator.py         # Single-pass RouteNetEvaluator (streaming metrics + Aim + JSON summary)
│   └── utils/
│       ├── device.py               # Deterministic seeding and device resolution
│       ├── checkpoint.py           # Flexible .pth loader (state_dict / model_state_dict / raw + DDP strip + checks)
│       ├── metrics.py              # MultiThresholdDRCMetricAccumulator (exact match to uroute/src/utils/metrics.py)
│       └── aim_logger.py           # Aim logging (scalars, ROC curve, CM heatmap, qualitative maps)
├── test.py                         # Hydra entrypoint
├── requirements.txt
└── README.md
```

## Specifying the Full Test Set

Three supported modes (all evaluated as one pooled forward pass):

```bash
cd test_routenet

# 1. CSV annotation file (matches drc_prediction/test.py, e.g., test_merged.csv)
python test.py gpu_id=0 \
  dataset.data_root=/path/to/training_set_9ch/DRC \
  dataset.ann_file=../drc_prediction/files/test_merged.csv \
  test.checkpoint_path=/path/to/model_iters_200000.pth

# 2. Directory scan filtered by test_designs (default list: zero-riscy-a, zero-riscy-b, Vortex-large, NVDLA-large)
python test.py gpu_id=0 \
  dataset.data_root=/path/to/training_set_9ch/DRC \
  test.checkpoint_path=/path/to/model_iters_200000.pth

# 3. Entire directory (all .npy feature/label pairs under data_root)
python test.py gpu_id=0 \
  dataset.data_root=/path/to/training_set_9ch/DRC \
  dataset.test_designs=null \
  test.checkpoint_path=/path/to/model_iters_200000.pth
```

### Optional Overrides

```bash
# Enable URoute per-map min-max label normalization, share Aim repo, or run BatchNorm RouteNet
python test.py gpu_id=0 \
  dataset.data_root=/path/to/training_set_9ch/DRC \
  dataset.ann_file=../drc_prediction/files/test_merged.csv \
  dataset.normalize_label=true \
  model.model_type=RouteNet \
  test.batch_size=16 \
  test.checkpoint_path=/path/to/routenet_bn.pth \
  aim.repo=../uroute/aim_logs \
  aim.experiment=routenet_circuitnet_drc
```

## Outputs

- **Console & Hydra log:** `outputs/<date>/<time>/test.log` (periodic batch progress controlled by `test.log_interval`).
- **JSON summary:** `outputs/<date>/<time>/test_results.json` (when `test.save_json=true`), containing `metadata` and pooled `metrics` (`num_samples`, `num_valid_gt_samples`, `loss_mse`, `accuracy`, `roc_auc`, `f1_score`, `tpr`, `fpr`, `precision`, `cm_tn`, `cm_fp`, `cm_fn`, `cm_tp`, `confusion_matrix`).
- **Aim repository:** scalars (`loss_mse`, `accuracy`, `roc_auc`, `f1_score`, `tpr`, `cm_tn`, `cm_fp`, `cm_fn`, `cm_tp`) and images (`roc_curve`, `confusion_matrix`, `qualitative_maps`) logged at `step=0` with `context={"subset": "test", "model": <model_type>}`.

## Notes

- **Streaming metrics:** `MultiThresholdDRCMetricAccumulator` computes MSE, micro-pooled confusion counts, and macro-averaged trapezoidal ROC-AUC batch-by-batch, avoiding holding all test predictions in RAM (safe for full CircuitNet test sets like the 6,753-sample `test_merged.csv`).
- **Checkpoint compatibility:** supports `{"state_dict": ...}` (`drc_prediction/train.py`), `{"model_state_dict": ...}`, and raw tensor dicts, strips optional `module.` prefixes, and validates `in_channels` and `BatchNorm` vs `GroupNorm` consistency before loading.
- **Qualitative feature panel:** `aim.qualitative_feature_channel` defaults to `2` (`RUDY_long` in the 9-channel CircuitNet DRC feature ordering).
