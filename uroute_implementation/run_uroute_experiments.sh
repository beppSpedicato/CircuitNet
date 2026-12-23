#!/bin/bash

# Sequential URoute train -> test -> augmented metrics runner.
# Usage:
#   ./run_uroute_experiments.sh                # full train + test + augmented metrics
#   ./run_uroute_experiments.sh --per-design   # also run per-design test & ROC/PRC

set -euo pipefail

PER_DESIGN=false
if [[ "${1:-}" == "--per-design" ]]; then
    PER_DESIGN=true
fi

TRAIN_CFG="uroute_train_merged"
TEST_CFG="uroute_test_merged"
AUG_CFG="uroute_augmented_metrics"
TEST_DESIGNS=("zero-riscy" "zero-riscy-a" "zero-riscy-b" "Vortex-large" "nvdla-large")

echo "=========================================================="
echo "URoute Pipeline: ${TRAIN_CFG}"
echo "=========================================================="

if [[ ! -f "./files/splits/split_summary.json" ]]; then
    echo "--> Generating 60/20/20 per-task splits..."
    python preprocess_scripts/partition_tasks.py
fi

echo "--> Meta-training URoute (${TRAIN_CFG})..."
python train.py --config-name="${TRAIN_CFG}"

echo "--> Testing URoute (${TEST_CFG})..."
python test.py --config-name="${TEST_CFG}"

if [[ "${PER_DESIGN}" == "true" ]]; then
    for DESIGN in "${TEST_DESIGNS[@]}"; do
        echo "--> Per-design test: ${DESIGN}"
        python test.py --config-name="${TEST_CFG}" --specific-design "${DESIGN}"
    done
fi

echo "--> Computing augmented DRC metrics (${AUG_CFG})..."
python drc_augmented_metrics.py --config-name="${AUG_CFG}"

echo "=========================================================="
echo "URoute experiment completed successfully."
echo "=========================================================="
