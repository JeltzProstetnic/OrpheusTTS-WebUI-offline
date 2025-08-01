#!/bin/bash

set -e  # Exit on error

echo "Setting up Offline OrpheusTTS with Voice Cloning..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3.10 -m venv venv
    echo "Virtual environment created."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install required packages
echo "Installing required packages..."
pip install --upgrade pip

# Create necessary directories
mkdir -p voice_profiles
mkdir -p checkpoints
mkdir -p temp_audio
mkdir -p checkpoints/whisper_models  # NEW: For offline whisper models

# NEW: Handle CUDNN dependencies for GPU acceleration
echo "Checking CUDA/CUDNN setup..."

if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA GPU detected, installing CUDNN dependencies..."
    pip install nvidia-cublas-cu11 nvidia-cudnn-cu11

    # Set library paths
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64

    echo "GPU acceleration enabled"
else
    echo "No NVIDIA GPU detected, will use CPU-only mode"
fi

# Install offline requirements
pip install -r requirements_offline.txt

# Set environment variables for offline mode
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GRADIO_ANALYTICS_ENABLED=0

# NEW: Pre-download Whisper models for offline use
# echo "Pre-downloading Whisper models for offline transcription..."
# python3 -c "
# from audio_transcriber import AudioTranscriber
# transcriber = AudioTranscriber()
# print('Downloading English model...')
# transcriber.ensure_model_downloaded('en')
# print('Downloading German model...')
# transcriber.ensure_model_downloaded('de')
# print('Whisper models ready for offline use!')
# "

# Verify local models exist
if [ ! -d "checkpoints/orpheus-3b-0.1-ft" ]; then
    echo "Warning: Orpheus model not found in checkpoints/orpheus-3b-0.1-ft"
    echo "Please ensure you have downloaded the model locally"
fi

# Verify local models exist
if [ ! -d "checkpoints/whisper_models" ]; then
    echo "Warning: Whisper model not found in checkpoints/whisper_models"
    echo "Please ensure you have downloaded the model locally"
fi

echo "Setup complete! Run with: python orpheus_ui.py"
