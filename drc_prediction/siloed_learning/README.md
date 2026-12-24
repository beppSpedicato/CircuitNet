# Siloed Learning Pipeline (`RouteNetGroupNorm` + `BiasedMSELoss`)

Pure-stdlib orchestration scripts that train one independent `RouteNetGroupNorm` + `BiasedMSELoss` model per `design_name` silo in `drc_prediction/files/train_merged.csv` (9 silos, 100,000 steps each), evaluate each model on every individual design in `drc_prediction/files/test_merged.csv` (5 designs) plus the full test set (`ALL`), and write all 54 results into a single CSV table.

Existing `drc_prediction/train.py`, `test.py`, and `utils/metrics.py` are not modified.

## Directory Layout

All generated files, configs, checkpoints, logs, and results are written under `drc_prediction/siloed_learning/siloed_training/`:

```text
drc_prediction/siloed_learning/
├── siloed_utils.py
├── run_siloed_pipeline.py
├── run_siloed_test_only.py
├── README.md
├── tests/
│   └── test_siloed_utils.py
└── siloed_training/
    ├── metadata/                     # train_<design_name>.csv (9 files)
    ├── configs/
    │   ├── train/                    # drc_train_<design_name>_BS_GN.yaml (9 files)
    │   └── test/                     # drc_test_<design_name>_BS_GN.yaml (9 files)
    ├── runs/
    │   └── <design_name>/
    │       ├── model_iters_*.pth
    │       └── eval/
    │           ├── ALL/roc_prc.csv
    │           └── <test_design>/roc_prc.csv
    ├── logs/                         # train_<design>.log, test_<train>_on_<target>.log
    ├── hydra_logs/                   # Redirected Hydra run logs
    └── results/
        └── siloed_test_results.csv
```

Intermediate `eval/<target>/test_result/*.npy` prediction maps are automatically deleted after `roc_prc.csv` is read (pass `--keep-preds` to retain them).

## Remote Server Usage

Run commands from `drc_prediction/`:

### 1. Smoke test (small silo, short run)
```bash
cd drc_prediction
python siloed_learning/run_siloed_pipeline.py \
  --silos nvdla-small \
  --max-iters 200 \
  --save-freq 200 \
  --test-designs nvdla-large ALL
```

### 2. Full 9-silo × 100k-step run
```bash
cd drc_prediction
python siloed_learning/run_siloed_pipeline.py
```

Add `--resume` to continue an interrupted sweep without re-training completed checkpoints or re-running finished `(train_silo, test_design)` tests.

### 3. Multi-GPU sharding
```bash
# Terminal 1 (GPU 0)
python siloed_learning/run_siloed_pipeline.py \
  --gpu 0 --silos RISCY RISCY-FPU RISCY-a RISCY-b RISCY-FPU-a

# Terminal 2 (GPU 1)
python siloed_learning/run_siloed_pipeline.py \
  --gpu 1 --silos RISCY-FPU-b Vortex-small nvdla-small openc910-1
```

### 4. Backup test-only script
Re-run evaluation on already-trained checkpoints:
```bash
cd drc_prediction
python siloed_learning/run_siloed_test_only.py
```

Rebuild `siloed_test_results.csv` purely from saved `logs/test_*.log` and `eval/*/roc_prc.csv` (no GPU inference):
```bash
cd drc_prediction
python siloed_learning/run_siloed_test_only.py --recompute-from-logs
```

### 5. Local dry-run / unit tests (no PyTorch or dataset needed)
```bash
python3 -m unittest discover -s drc_prediction/siloed_learning/tests -v
python3 drc_prediction/siloed_learning/run_siloed_pipeline.py --dry-run
python3 drc_prediction/siloed_learning/run_siloed_test_only.py --dry-run
```

## Result Table Schema (`siloed_test_results.csv`)

Columns: `train_silo, test_design, accuracy, f1, roc_auc, nrms, ssim, precision, recall, checkpoint, status`.

- `accuracy`, `precision`, `recall`, `f1` follow the exact row-filtering and confusion-matrix summation convention in `drc_prediction/test.py` and `drc_prediction/sweep_seed_results.ipynb` over `roc_prc.csv`.
- `nrms`, `ssim`, `roc_auc` are parsed from `test.py` stdout. If `metrics.py::roc_prc()` fails on a small subset during cubic-spline PRC interpolation (`<4` unique points) after `roc_prc.csv` is already written, `roc_auc` is recovered via the identical trapezoidal integration and `status` is recorded as `partial_roc_fallback`.
