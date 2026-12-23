# URoute Implementation (DRC Violation Prediction)

Self-contained PyTorch + Hydra + Aim implementation of:
> Z. Lin, Y. Lin, G. Liu, and G. Du, *"URoute: Universal Routability Prediction,"* IEEE TCAD, Vol. 45, No. 7, July 2026.

Designed to mirror the conventions, Aim logging schema, and output directory structure of `drc_prediction/` while implementing URoute's 4-channel few-shot meta-learning pipeline.

## Input Data Contract

Each `.npy` file on the remote GPU server is tailored for URoute:
- **Features:** `(256, 256, 4)` HWC (`RUDY`, `PinRUDY`, `MacroRegion`, `CellDensity`, normalized to `[0, 1]`).
- **Labels:** `(256, 256, 1)` HWC or `(256, 256)` 2D DRC maps clipped to `[0, 200]` and divided by `200` (`label_scale=200`).
- **Splits:** `files/train_merged.csv` (9 designs, 14,276 samples) and `files/test_merged.csv` (5 designs, 6,753 samples), partitioned per task into disjoint **60% / 20% / 20%** `{d_s, d_v, d_t}` splits under `files/splits/`.

## Quick Start (Remote GPU Server)

```bash
cd uroute_implementation

# 0. Pre-flight verification (synthetic CPU test + verify real .npy paths exist)
python tests/test_uroute_synthetic.py
python preprocess_scripts/partition_tasks.py --dataroot /PATH/TO/YOUR/4CH/DRC_DATA

# 1. Start Aim tracking (if not already initialized)
aim init
aim up -p 43800

# 2. Optional 20-iter GPU smoke test
python train.py dataroot=/PATH/TO/YOUR/4CH/DRC_DATA \
    max_iters=20 print_freq=10 eval_freq_epochs=1 val_max_samples=20 \
    save_path=./work_dirs/smoke_test

# 3. Full run (train -> test -> augmented metrics)
python train.py dataroot=/PATH/TO/YOUR/4CH/DRC_DATA
python test.py dataroot=/PATH/TO/YOUR/4CH/DRC_DATA
python drc_augmented_metrics.py dataroot=/PATH/TO/YOUR/4CH/DRC_DATA

# Or use the sequential runner:
./run_uroute_experiments.sh            # add --per-design for per-design test runs
```

## Common Hydra Overrides & Experiments

```bash
# Single-design test (writes to <save_path>/<DESIGN>/)
python test.py --specific-design zero-riscy-b dataroot=/PATH/TO/YOUR/4CH/DRC_DATA

# Shot-count sweep (URoute Fig. 7: 1 to 7 shots)
for K in 1 2 3 4 5 6 7; do
    python test.py num_shots=$K tag="URoute_${K}shot" dataroot=/PATH/TO/YOUR/4CH/DRC_DATA
done

# 4 disjoint support-split robustness study (URoute Table IV)
for S in 0 1 2 3; do
    python test.py support_mode=fixed_subset support_split_id=$S \
        tag="URoute_5shot_split${S}" dataroot=/PATH/TO/YOUR/4CH/DRC_DATA
done

# Ablation configs
python train.py --config-name=uroute_train_epi_aug dataroot=/PATH/TO/YOUR/4CH/DRC_DATA
python train.py --config-name=uroute_train_imp_noaug dataroot=/PATH/TO/YOUR/4CH/DRC_DATA
python train.py --config-name=uroute_train_biased_mse dataroot=/PATH/TO/YOUR/4CH/DRC_DATA

# Single-feature ablation (URoute Fig. 9, e.g., drop channel 0)
python train.py feature_channels=[1,2,3] in_channels=3 \
    save_path=./work_dirs/uroute_drop_ch0 dataroot=/PATH/TO/YOUR/4CH/DRC_DATA
```

## Output Structure (`work_dirs/<exp_name>/`)

- `model_iters_<K>.pth`, `model_best.pth` (`{'state_dict', 'iter_num', 'epoch', 'sampler_state'}`)
- `train_split_manifest.json` (resolved Hydra config + `split_summary.json`)
- `test_result/*.npy` (per-sample predictions `(1, 1, 256, 256)`)
- `roc_prc.csv` (headerless `threshold,id,tn,fp,fn,tp`, exact `drc_prediction/` schema)
- `per_design_summary.csv` (per-design `loss, NRMS, SSIM, AUC_ROC, PRC, ACC_thr, TPR_thr, FPR_thr, F1_thr, Precision_thr`)
- `augmented_metrics.csv` (exact `drc_prediction/` schema + `design` column)
- `<design_name>/` (created when `--specific-design` is passed)

## Aim Experiment Names

- `uroute_drc_train`: `Pixel Loss`, `Weighted Loss`, `Learning Rate`, `Epoch Loss`, `Task Prob`, `Task Loss`, `Val Pixel Loss`, `Val NRMS`, `Val SSIM` (+ per-`task` val metrics)
- `uroute_drc_test`: `Test Loss (dist)`, `Test Loss`, `Test NRMS (dist)`, `Test SSIM (dist)`, `Test Avg NRMS`, `Test Avg SSIM`, `Test Accuracy`, `Test Precision`, `Confusion TP/TN/FP/FN`, `ROC_TPR`, `ROC_FPR`, `Test AUC ROC`, `Test PRC`, `Test Accuracy @thr`, `Test Precision @thr`, `Test TPR @thr`, `Test FPR @thr`, `Test F1 @thr` (+ per-`design` scalars)
- `uroute_drc_augmented_metrics`: `Test {metric} (dist)`, `Test samples`, `Test samples with violations`, `Test Avg {metric}` (+ per-`design` averages)
