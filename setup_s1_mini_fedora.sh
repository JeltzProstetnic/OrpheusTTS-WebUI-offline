#!/bin/bash
set -e

echo "Setting up Orpheus + OpenAudio S1-Mini TTS WebUI on Fedora..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3.10 -m venv venv || python3 -m venv venv
    echo "Virtual environment created."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install basic requirements
echo "Installing requirements..."
pip install -r requirements_offline.txt

# Create necessary directories
mkdir -p voice_profiles
mkdir -p checkpoints
mkdir -p temp_audio

# Create placeholder for OpenAudio S1-Mini model
mkdir -p checkpoints/openaudio-s1-mini
echo "OpenAudio S1-Mini model directory" > checkpoints/openaudio-s1-mini/README.txt

# Set environment variables for offline mode
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GRADIO_ANALYTICS_ENABLED=0

echo ""
echo "Setup complete!"
echo ""
echo "To download OpenAudio S1-Mini model offline:"
echo "1. On a machine with internet, run:"
echo "   huggingface-cli download fishaudio/openaudio-s1-mini --local-dir openaudio-s1-mini"
echo "2. Copy the openaudio-s1-mini folder to checkpoints/ on this machine"
echo ""
echo "Model info:"
echo "- OpenAudio S1-Mini: 0.5B parameters, supports 13+ languages"
echo "- Emotion markers: (happy), (sad), (angry), (excited), etc."
echo "- Voice cloning with short reference audio"
echo ""
echo "Run with: python multi_model_gradio.py"
