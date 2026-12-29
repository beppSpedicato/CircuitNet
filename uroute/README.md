# URoute su CircuitNet (Task DRC)

Implementazione PyTorch di **URoute** per predizione DRC few-shot su dataset CircuitNet preprocessato (4 canali di feature in input, 1 mappa DRC in output), con gestione configurazioni tramite **Hydra**, tracking esperimenti tramite **Aim**, selezione esplicita della GPU (`cuda:<id-gpu>`) e checkpoint `.pth`.

## Struttura

```text
uroute/
├── conf/
│   ├── config.yaml                 # Configurazione root Hydra
│   ├── dataset/circuitnet_drc.yaml # Path dataset, design train/test, split 60/20/20, augmentation
│   ├── model/uroute.yaml           # Architettura (livelli, canali, GroupNorm, cross-matching)
│   ├── train/default.yaml          # AdamW, CosineAnnealingLR, Importance Sampling, checkpointing
│   ├── test/default.yaml           # Checkpoint .pth, shot-scaling (1..7), subset robustezza
│   └── aim/default.yaml            # Repo Aim, esperimento, logging ROC/CM/mappe qualitative
├── src/
│   ├── datasets/
│   │   ├── circuitnet_drc.py       # Caricamento .npy, normalizzazione, split d_s/d_v/d_t
│   │   ├── transforms.py           # GeometricAugmentation indipendente Query/Support
│   │   └── sampler.py              # ImportanceSamplingTaskManager (buffer H=10, gamma=0.01)
│   ├── models/
│   │   ├── blocks.py               # ResBlock (GroupNorm + ReLU + skip 1x1)
│   │   ├── cross_matching.py       # CrossMatchingModule (Eq. 12-14)
│   │   └── uroute.py               # Query/Support Encoder + Cross-Matching + Decoder
│   ├── engine/
│   │   ├── trainer.py              # Loop di meta-training con Importance Sampling e validazione
│   │   └── evaluator.py            # Valutazione N-shot, shot-scaling e robustezza 4-subset
│   └── utils/
│       ├── device.py               # Seed deterministico e risoluzione cuda:<gpu_id>
│       ├── metrics.py              # ACC, ROC-AUC, F1, TPR, Confusion Matrix, soglia tau
│       ├── checkpoint.py           # Salvataggio/caricamento atomico checkpoint .pth
│       └── aim_logger.py           # Wrapper Aim per scalari, ROC, CM e mappe qualitative
├── train.py                        # Entrypoint Hydra per il meta-training
├── test.py                         # Entrypoint Hydra per il meta-testing
├── requirements.txt
└── README.md
```

## Installazione

```bash
cd uroute
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Esecuzione da CLI

```bash
# 1. Dry-run di verifica (100 iterazioni)
python train.py gpu_id=0 \
  dataset.data_root=/path/to/training_set/DRC \
  train.max_iterations=100 \
  train.eval_interval=50

# 2. Training completo su GPU 0
python train.py gpu_id=0 dataset.data_root=/path/to/training_set/DRC

# 2b. Training singolo su 2 GPU in parallelo (DDP con torchrun)
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py \
  dataset.data_root=/path/to/training_set/DRC

# 3. Training su GPU 1 con override design e nome esperimento Aim
python train.py gpu_id=1 \
  dataset.data_root=/path/to/training_set/DRC \
  dataset.train_designs='[RISCY-a,RISCY-b,RISCY-FPU-a,RISCY-FPU-b]' \
  aim.experiment=uroute_28nm_only

# 4. Resume da checkpoint
python train.py gpu_id=0 \
  dataset.data_root=/path/to/training_set/DRC \
  train.resume_checkpoint=outputs/<run>/checkpoints/last_model.pth

# 5. Testing completo (5-shot, shot-scaling 1..7, robustezza 4 subset)
python test.py gpu_id=0 \
  dataset.data_root=/path/to/training_set/DRC \
  dataset.test_designs='[zero-riscy-a,zero-riscy-b,Vortex-large,NVDLA-large]' \
  test.checkpoint_path=outputs/<run>/checkpoints/best_model.pth

# 6. Avvio dashboard Aim
aim up --repo ./aim_logs
```

## Note operative

- **Matching design case-insensitive:** i file CircuitNet N14 usano nomi minuscoli (es. `openc910-1_...`, `nvdla-large_...`), mentre la configurazione usa `OpenC910-1` e `NVDLA-large`. Il matcher risolve automaticamente entrambi i formati N14 (`<design>_...`) e N28 (`<id>-<design>-<macro>-...`).
- **Split sicuro per design scarsi:** per design con pochi campioni (es. `M=11`), viene garantito `|d_s| >= max(5, floor(0.6 * M))` e almeno 1 campione in `d_v` e `d_t` (`7 / 2 / 2`).
- **Disattivazione Aim rapida:** `aim.enabled=false`.
- **Forzare CPU:** `device=cpu`.
