#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Array of configuration IDs
CONFIGS=('ALL' 'N14' 'N28' 'zero-riscy' 'zero-riscy-a' 'zero-riscy-b' 'nvdla-large' 'vortex-large')

echo "Starting sequential execution of 5 DRC Prediction configurations..."
echo "Logs will be recorded by Aim."

for ID in "${CONFIGS[@]}"; do
    echo "=========================================================="
    echo "Running Configuration ID: ${ID}"
    echo "=========================================================="
    echo "--> Training Config ${ID}"
    # python train.py --config-name="DRC_TRAIN_${ID}"

    # sleep 2  # Add a short pause between training and testing
    
    echo "--> Testing Config ${ID}"
    python light_test.py --config-name="DRC_TEST_${ID}"

    echo "--> Augmented metrics Config ${ID}"
    # python drc_augmented_metrics.py --config-name="drc_augmented_metrics_${ID}"

    echo "Configuration ${ID} completed successfully."
    echo ""
done

echo "All 5 configurations have been trained and tested!"
