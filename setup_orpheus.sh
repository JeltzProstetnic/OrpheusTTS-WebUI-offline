#!/bin/bash
set -e  # Exit on error

echo "======================================="
echo "OrpheusTTS-WebUI Setup Script"
echo "======================================="

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install required packages
echo "Installing required packages..."
pip install --upgrade pip

# Install other required packages
echo "Installing other dependencies..."
pip install orpheus-speech gradio vllm torch
pip install snac librosa soundfile torchaudio

# Create launch script
echo "Creating launch script..."
cat > launch_orpheus.sh << 'EOF'
#!/bin/bash
set -e

# Activate virtual environment
source venv/bin/activate

# Execute the wrapper script
python orpheus_wrapper.py
EOF

# Make the launch script executable
chmod +x launch_orpheus.sh

# Make the wrapper executable
echo "Making the wrapper script executable..."
chmod +x orpheus_wrapper.py

echo "Setup complete! Run ./launch_orpheus.sh to start the application."
echo "=======================================" 
