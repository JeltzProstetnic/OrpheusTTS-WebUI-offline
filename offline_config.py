import os
from pathlib import Path


# Ensure all models are loaded from local paths
def setup_offline_environment():
    # Point to your local model directory
    model_base_path = Path("./checkpoints")

    # Set environment for offline vLLM operation
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASHINFER"

    # Set  max sequence length to something that fits into 24GB VRAM
    os.environ["VLLM_MAX_MODEL_LEN"] = "8192"  # Reduced from 16384
    os.environ["VLLM_GPU_MEMORY_UTILIZATION"] = "0.9"  # Increased from 0.9

    # Disable any online model downloads
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"

    return model_base_path


def get_local_model_path(model_name="orpheus-3b-0.1-ft"):
    """Return absolute path to local model"""
    base_path = setup_offline_environment()
    return str(base_path / model_name)
