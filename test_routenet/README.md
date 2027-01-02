# RouteNet DRC Test Pipeline (Full Test Set & Per-Design Evaluation)

Self-contained **Hydra + Aim** test pipeline for evaluating a trained **RouteNet** / **RouteNetGroupNorm** `.pth` checkpoint over the CircuitNet DRC test set. By default, running `test.py` executes **both**:
1. **Full-designs evaluation** (`test.eval_full=true`): one pooled pass across all test samples.
2. **Per-design evaluation** (`test.eval_per_design=true`): one isolated pass per distinct design identity present in the test set.

Both modes use streaming multi-threshold metrics matching `uroute/src/utils/metrics.py` and `drc_prediction/test.py` with constant RAM usage.

## Structure

```text
test_routenet/
├── conf/
│   ├── config.yaml                 # Root Hydra config (seed, gpu_id, device, paths)
│   ├── dataset/circuitnet_drc.yaml # data_root, optional ann_file, test_designs, normalize_label
│   ├── model/routenet.yaml         # model_type (RouteNetGroupNorm / RouteNet), in_channels=9
│   ├── test/default.yaml           # checkpoint_path, batch_size, eval_full, eval_per_design, save_json, save_plots, log_interval
│   └── aim/default.yaml            # Aim repo, experiment, ROC/CM/qualitative flags
├── src/
│   ├── datasets/circuitnet_drc.py  # Dataset (CSV ann_file or directory scan + per-design subset loaders)
│   ├── models/
│   │   ├── routenet.py             # BatchNorm RouteNet (from drc_prediction)
│   │   └── routenet_groupnorm.py   # GroupNorm RouteNetGroupNorm (from drc_prediction)
│   ├── engine/evaluator.py         # RouteNetEvaluator (full + per-design streaming metrics, logs, plots, JSON, Aim)
│   └── utils/
│       ├── device.py               # Deterministic seeding and device resolution
│       ├── checkpoint.py           # Flexible .pth loader (state_dict / model_state_dict / raw + DDP strip + checks)
│       ├── metrics.py              # MultiThresholdDRCMetricAccumulator (exact match to uroute/src/utils/metrics.py)
│       └── aim_logger.py           # Aim tracking + standalone matplotlib figure saving
├── test.py                         # Hydra entrypoint
├── requirements.txt
└── README.md
```

## Specifying the Test Set

Three supported dataset discovery modes (each running full + per-design evaluation by default):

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

### Evaluation Mode & Output Options

In `conf/test/default.yaml`:
- `eval_full` (default `true`): run pooled evaluation over the full test set.
- `eval_per_design` (default `true`): run isolated evaluation for each design identity in the test set. (At least one of `eval_full` or `eval_per_design` must be `true`.)
- `save_json` (default `true`): write `test_results.json` for full and each design.
- `save_plots` (default `true`): save `roc_curve.png`, `confusion_matrix.png`, and `qualitative_maps.png` to disk independently of `aim.enabled`.

```bash
# Run only per-design evaluation without Aim, keeping disk plots & JSONs
python test.py device=cpu \
  dataset.data_root=/path/to/training_set_9ch/DRC \
  test.checkpoint_path=/path/to/model_iters_200000.pth \
  test.eval_full=false test.eval_per_design=true aim.enabled=false
```

## Outputs

Under Hydra's `<output_dir>` (`outputs/<date>/<time>/`):
- **Full-designs outputs** (when `test.eval_full=true`):
  - `<output_dir>/test.log` (root log containing full + per-design progress & summaries)
  - `<output_dir>/test_results.json` (when `test.save_json=true`)
  - `<output_dir>/roc_curve.png`, `confusion_matrix.png`, `qualitative_maps.png` (when `test.save_plots=true` and corresponding `aim.log_*` flags are enabled)
- **Per-design isolated outputs** (when `test.eval_per_design=true`, for each design `<safe_design>`):
  - `<output_dir>/designs/<safe_design>/test.log` (standalone per-design log)
  - `<output_dir>/designs/<safe_design>/test_results.json` (when `test.save_json=true`, including `"design_name"` in `metadata`)
  - `<output_dir>/designs/<safe_design>/roc_curve.png`, `confusion_matrix.png`, `qualitative_maps.png` (when `test.save_plots=true`)
- **Aim repository** (when `aim.enabled=true`):
  - Full-designs metrics & images tracked at `step=0` with `context={"subset": "test", "model": <model_type>}`.
  - Per-design metrics & images tracked at `step=0` with `context={"subset": "test", "model": <model_type>, "design": <design_name>}` so runs/series never overwrite each other.

## Notes

- **Streaming metrics:** `MultiThresholdDRCMetricAccumulator` computes MSE, micro-pooled confusion counts, and macro-averaged trapezoidal ROC-AUC batch-by-batch, avoiding holding all test predictions in RAM (safe for full CircuitNet test sets like the 6,753-sample `test_merged.csv`).
- **Checkpoint compatibility:** supports `{"state_dict": ...}` (`drc_prediction/train.py`), `{"model_state_dict": ...}`, and raw tensor dicts, strips optional `module.` prefixes, and validates `in_channels` and `BatchNorm` vs `GroupNorm` consistency before loading.
- **Qualitative feature panel:** `aim.qualitative_feature_channel` defaults to `2` (`RUDY_long` in the 9-channel CircuitNet DRC feature ordering).
