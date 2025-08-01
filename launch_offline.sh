#!/bin/bash

set -e

source venv/bin/activate

# Set all offline environment variables
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export GRADIO_ANALYTICS_ENABLED=0
export VLLM_NO_USAGE_STATS=1
export VLLM_DO_NOT_TRACK=1
export WANDB_DISABLED=true

# vLLM memory optimization
export VLLM_MAX_MODEL_LEN=8192
export VLLM_GPU_MEMORY_UTILIZATION=0.9

export NO_PROXY="127.0.0.1,localhost,::1"

# Check if model exists locally
if [ ! -d "checkpoints/orpheus-3b-0.1-ft" ]; then
    echo "WARNING: Orpheus model not found in checkpoints/orpheus-3b-0.1-ft"
    echo "Please ensure you have downloaded the model locally for offline operation"
fi

# Check if SNAC model cache exists
if [ ! -d "hubertsiuzdak/snac_24khz" ]; then
    echo "WARNING: SNAC model cache not found. Voice cloning may not work offline."
    echo "Please run with internet connection once to cache the SNAC model."
fi

echo "Environment configured. Launching application..."

# Launch the application
python orpheus_wrapper.py
