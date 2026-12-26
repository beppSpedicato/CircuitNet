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
├── run_siloed_test_by_node.py        # Single-design checkpoints on full N14/N28 test suites
├── run_node_siloed_pipeline.py       # Node-type (N14/N28) siloed sweep
├── run_node_siloed_test_only.py      # Backup test-only runner for N14/N28 silos
├── README.md
├── tests/
│   └── test_siloed_utils.py
├── siloed_training/
│   ├── metadata/                     # train_<design_name>.csv (9 files); test_N14.csv, test_N28.csv
│   ├── configs/
│   │   ├── train/                    # drc_train_<design_name>_BS_GN.yaml (9 files)
│   │   └── test/                     # drc_test_<design_name>_BS_GN.yaml (9 files)
│   ├── runs/
│   │   └── <design_name>/
│   │       ├── model_iters_*.pth
│   │       └── eval/
│   │           ├── ALL/roc_prc.csv
│   │           ├── <test_design>/roc_prc.csv
│   │           └── <test_node>/roc_prc.csv   # N14, N28 (from run_siloed_test_by_node.py)
│   ├── logs/                         # train_<design>.log, test_<train>_on_<target>.log
│   ├── hydra_logs/                   # Redirected Hydra run logs
│   └── results/
│       ├── siloed_test_results.csv
│       └── siloed_test_by_node_results.csv
└── siloed_training_node/
    ├── metadata/                     # train_N14.csv, train_N28.csv, test_N14.csv, test_N28.csv
    ├── configs/
    │   ├── train/                    # drc_train_<node>_BS_GN.yaml (2 files)
    │   └── test/                     # drc_test_<node>_BS_GN.yaml (2 files)
    ├── runs/
    │   └── <node>/
    │       ├── model_iters_*.pth
    │       └── eval/
    │           ├── ALL/roc_prc.csv
    │           └── <test_node>/roc_prc.csv
    ├── logs/                         # train_<node>.log, test_<train_node>_on_<target>.log
    ├── hydra_logs/                   # Redirected Hydra run logs
    └── results/
        └── siloed_node_test_results.csv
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

## Single-Design Checkpoints on Full `N14` / `N28` Test Suites

Evaluates each of the 9 already-trained single-design checkpoints under `siloed_training/runs/<design_name>/model_iters_<iter>.pth` on the full `N14` (3,589 samples) and `N28` (3,164 samples) test suites partitioned from `test_merged.csv` (9×2 = 18 evaluations by default; pass `ALL` explicitly via `--test-nodes` to include the full test set).

```bash
cd drc_prediction
# Evaluate all 9 single-design silos on N14 and N28
python siloed_learning/run_siloed_test_by_node.py

# Subset of silos and targets (optionally include ALL)
python siloed_learning/run_siloed_test_by_node.py \
  --silos RISCY RISCY-a \
  --test-nodes N14 N28 ALL

# Rebuild CSV from saved logs and roc_prc.csv (no GPU inference)
python siloed_learning/run_siloed_test_by_node.py --recompute-from-logs

# Local dry-run (no PyTorch or dataset needed)
python3 drc_prediction/siloed_learning/run_siloed_test_by_node.py --dry-run
```

Results are written to `siloed_training/results/siloed_test_by_node_results.csv` with columns:
`train_silo, test_node, accuracy, f1, roc_auc, nrms, ssim, precision, recall, checkpoint, status`.

## Node-Type Siloed Learning (`N14` vs `N28`)

Trains one independent `RouteNetGroupNorm` + `BiasedMSELoss` model per technology node silo partitioned from `train_merged.csv` and evaluates each on `N14`, `N28`, and `ALL` partitioned from `test_merged.csv` (2×3 = 6 evaluations). All artifacts are isolated under `drc_prediction/siloed_learning/siloed_training_node/` (configurable via `--training-dir`).

- **Train splits** (`train_merged.csv`, 14,276 total): `N14` = 7,198 samples, `N28` = 7,078 samples.
- **Test splits** (`test_merged.csv`, 6,753 total): `N14` = 3,589 samples, `N28` = 3,164 samples, `ALL` = 6,753 samples.
- Per-node evaluation uses Hydra overrides (`save_path` and `ann_file_test`) without `--specific-design`, leaving `drc_prediction/test.py` unmodified.

### 1. Smoke test (single node, short run)
```bash
cd drc_prediction
python siloed_learning/run_node_siloed_pipeline.py \
  --nodes N14 \
  --max-iters 200 \
  --save-freq 200 \
  --test-nodes N14 N28 ALL
```

### 2. Full 2-node × 100k-step run
```bash
cd drc_prediction
python siloed_learning/run_node_siloed_pipeline.py
```

Add `--resume` to continue an interrupted sweep without re-training completed checkpoints or re-running finished `(train_node, test_node)` evaluations.

### 3. Multi-GPU sharding
```bash
# Terminal 1 (GPU 0)
python siloed_learning/run_node_siloed_pipeline.py --gpu 0 --nodes N14

# Terminal 2 (GPU 1)
python siloed_learning/run_node_siloed_pipeline.py --gpu 1 --nodes N28
```

### 4. Backup test-only script
Re-run evaluation on already-trained node checkpoints:
```bash
cd drc_prediction
python siloed_learning/run_node_siloed_test_only.py
```

Rebuild `siloed_node_test_results.csv` purely from saved `logs/test_*.log` and `eval/*/roc_prc.csv` (no GPU inference):
```bash
cd drc_prediction
python siloed_learning/run_node_siloed_test_only.py --recompute-from-logs
```

### 5. Local dry-run / unit tests (no PyTorch or dataset needed)
```bash
python3 -m unittest discover -s drc_prediction/siloed_learning/tests -v
python3 drc_prediction/siloed_learning/run_node_siloed_pipeline.py --dry-run
python3 drc_prediction/siloed_learning/run_node_siloed_test_only.py --dry-run
```

### Node Result Table Schema (`siloed_node_test_results.csv`)

Columns: `train_node, test_node, accuracy, f1, roc_auc, nrms, ssim, precision, recall, checkpoint, status`.
