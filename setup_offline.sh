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

# Install offline requirements
pip install -r requirements_offline.txt

# Set environment variables for offline mode
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GRADIO_ANALYTICS_ENABLED=0

# Verify local models exist
if [ ! -d "checkpoints/orpheus-3b-0.1-ft" ]; then
    echo "Warning: Orpheus model not found in checkpoints/orpheus-3b-0.1-ft"
    echo "Please ensure you have downloaded the model locally"
fi

echo "Setup complete! Run with: python orpheus_ui.py"
