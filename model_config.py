#!/usr/bin/env python3
"""
Multi-model configuration for Orpheus and Fish-Speech TTS models
"""
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class ModelConfig:
    name: str
    model_type: str  # "orpheus" or "openaudio-s1-mini"
    checkpoint_path: str
    requires_vllm: bool = False
    memory_requirement: str = "8GB"
    supports_voice_cloning: bool = True


class ModelManager:
    """Manages different TTS model configurations"""

    def __init__(self):
        self.models = {
            "orpheus-3b": ModelConfig(
                name="Orpheus 3B",
                model_type="orpheus",
                checkpoint_path="checkpoints/orpheus-3b-0.1-ft",
                requires_vllm=True,
                memory_requirement="12GB",
                supports_voice_cloning=True
            ),
            "openaudio-s1-mini": ModelConfig(
                name="OpenAudio S1-Mini",
                model_type="openaudio-s1-mini",
                checkpoint_path="checkpoints/openaudio-s1-mini",
                requires_vllm=False,
                memory_requirement="6GB",  # Much smaller than full S1
                supports_voice_cloning=True
            )
        }

    def get_model_config(self, model_id: str) -> Optional[ModelConfig]:
        return self.models.get(model_id)

    def get_available_models(self) -> Dict[str, str]:
        """Return dict of available models {id: display_name}"""
        available = {}
        for model_id, config in self.models.items():
            if Path(config.checkpoint_path).exists():
                available[model_id] = config.name
        return available


def setup_openaudio_environment():
    """Set up environment variables for OpenAudio S1-Mini"""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Disable any telemetry
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"


def setup_orpheus_environment():
    """Set up environment variables for Orpheus (existing)"""
    model_base_path = Path("./checkpoints")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    try:
        import flashinfer
        os.environ["VLLM_ATTENTION_BACKEND"] = "FLASHINFER"
    except ImportError:
        # Fallback to XFORMERS or default
        os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
        print("Warning: FLASHINFER not available, using XFORMERS backend")

    os.environ["VLLM_MAX_MODEL_LEN"] = "8192"
    os.environ["VLLM_GPU_MEMORY_UTILIZATION"] = "0.9"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    return model_base_path
