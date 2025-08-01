#!/usr/bin/env python3
"""
Multi-Model TTS WebUI supporting both Orpheus and Fish-Speech
"""
import asyncio
import logging
import os
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import gradio as gr
import torch

# Import model wrappers
from model_config import ModelManager, setup_openaudio_environment, setup_orpheus_environment
from openaudio_s1_mini_wrapper import OpenAudioS1MiniModel

# Import existing Orpheus components
from orpheus_tts import OrpheusModel
from snac import SNAC

# Setup logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("multi_model_ui")

# Constants
PROFILE_DIR = Path("voice_profiles")
PROFILE_DIR.mkdir(exist_ok=True)


class MultiModelTTS:
    """Manager for multiple TTS models"""

    def __init__(self):
        self.model_manager = ModelManager()
        self.current_model = None
        self.current_model_id = None
        self.loaded_models: Dict[str, Any] = {}

    def load_model(self, model_id: str):
        """Load a specific model"""
        if self.current_model_id == model_id and self.current_model is not None:
            return  # Model already loaded

        config = self.model_manager.get_model_config(model_id)
        if not config:
            raise ValueError(f"Unknown model: {model_id}")

        log.info(f"Loading model: {config.name}")

        # Cleanup current model
        if self.current_model is not None:
            self._cleanup_current_model()

        # Load new model
        if config.model_type == "orpheus":
            setup_orpheus_environment()
            self.current_model = OrpheusModel(model_name=config.checkpoint_path)
        elif config.model_type == "openaudio-s1-mini":
            setup_openaudio_environment()
            self.current_model = OpenAudioS1MiniModel(model_name=config.checkpoint_path)
        else:
            raise ValueError(f"Unsupported model type: {config.model_type}")

        self.current_model_id = model_id
        log.info(f"Model {config.name} loaded successfully")

    def _cleanup_current_model(self):
        """Clean up current model resources"""
        if hasattr(self.current_model, 'cleanup'):
            self.current_model.cleanup()
        del self.current_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate_speech(self, model_id: str, **kwargs):
        """Generate speech using specified model"""
        self.load_model(model_id)
        return self.current_model.generate_speech(**kwargs)

    def get_model_type(self, model_id: str) -> str:
        """Get model type for UI adjustments"""
        config = self.model_manager.get_model_config(model_id)
        return config.model_type if config else "unknown"


# Global model manager
tts_manager = MultiModelTTS()


def create_voice_profile_fish_speech(
        ref_audio: str,
        ref_text: str,
        custom_name: str,
        model_id: str
):
    """Create voice profile for Fish-Speech models"""
    if not ref_audio or not custom_name.strip():
        return gr.Dropdown(), "⚠️ Please provide audio and name."

    try:
        # Ensure Fish-Speech model is loaded
        tts_manager.load_model(model_id)

        # Save voice profile (Fish-Speech uses different encoding)
        profile_path = PROFILE_DIR / f"{custom_name}.txt"
        with profile_path.open("w") as f:
            f.write(f"{ref_text}\n")
            f.write(f"ref_audio:{ref_audio}\n")
            f.write(f"model_type:fish-speech\n")

        # Refresh voice list
        voices = get_available_voices()

        return (
            gr.Dropdown(choices=voices, value=custom_name),
            f"✅ Voice '{custom_name}' saved for Fish-Speech."
        )

    except Exception as e:
        log.error(f"Voice profile creation failed: {e}")
        return gr.Dropdown(), f"❌ Error: {str(e)}"


def generate_tts(
        text: str,
        model_id: str,
        voice: str,
        temperature: float,
        top_p: float,
        rep_penalty: float,
        max_tokens: int,
):
    """Generate TTS with selected model"""
    if not text.strip():
        return None, "✋ Please enter some text."

    try:
        start_time = time.perf_counter()

        # Load voice profile if custom voice selected
        reference_audio = None
        reference_text = None

        if voice and voice not in ["Random", "Default"]:
            profile_path = PROFILE_DIR / f"{voice}.txt"
            if profile_path.exists():
                with profile_path.open("r") as f:
                    lines = f.read().strip().split('\n')
                    if len(lines) >= 2:
                        reference_text = lines[0]
                        for line in lines[1:]:
                            if line.startswith("ref_audio:"):
                                reference_audio = line.split(":", 1)[1]
                                break

        # Generate speech
        model_type = tts_manager.get_model_type(model_id)

        if model_type == "fish-speech":
            stream = tts_manager.generate_speech(
                model_id=model_id,
                prompt=text,
                voice=voice,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                max_tokens=max_tokens,
                reference_audio=reference_audio,
                reference_text=reference_text
            )
        else:  # orpheus
            stream = tts_manager.generate_speech(
                model_id=model_id,
                prompt=text,
                voice=voice,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                max_tokens=max_tokens
            )

        # Save output
        wav_out = Path(f"output_{int(time.time())}.wav")
        duration = write_stream_to_wav(stream, wav_out)

        elapsed = time.perf_counter() - start_time
        msg = f"✅ Generated {duration:.2f}s audio in {elapsed:.1f}s using {model_id}"

        return str(wav_out), msg

    except Exception as e:
        log.error(f"TTS generation failed: {e}")
        return None, f"❌ Error: {str(e)}"


def write_stream_to_wav(audio_stream, wav_path: Path, sr: int = 24000) -> float:
    """Write audio stream to WAV file"""
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)

        total_frames = 0
        for chunk in audio_stream:
            frames = len(chunk) // (wf.getsampwidth() * wf.getnchannels())
            total_frames += frames
            wf.writeframes(chunk)

    return total_frames / sr


def get_available_voices() -> List[str]:
    """Get list of available voice profiles"""
    voices = ["Random", "Default"]

    for profile_file in PROFILE_DIR.glob("*.txt"):
        voices.append(profile_file.stem)

    return voices


def on_model_change(model_id: str):
    """Handle model selection change"""
    config = tts_manager.model_manager.get_model_config(model_id)
    if config:
        model_info = f"**Model:** {config.name}\n**Type:** {config.model_type}\n**Memory:** {config.memory_requirement}"
        return gr.Markdown(value=model_info)
    return gr.Markdown(value="Model information not available")


def create_ui():
    """Create the multi-model Gradio interface"""

    # Get available models
    available_models = tts_manager.model_manager.get_available_models()
    if not available_models:
        raise RuntimeError("No models found! Please check your model checkpoints.")

    initial_voices = get_available_voices()

    with gr.Blocks(
            title="Multi-Model TTS WebUI",
            theme=gr.themes.Default(),
    ) as demo:
        gr.Markdown("""
        # 🎤 Multi-Model TTS WebUI

        **Support for multiple TTS models:**
        * Orpheus - High-quality neural TTS with vLLM
        * Fish-Speech S1-Mini - Fast multilingual TTS
        * Voice cloning and custom profiles
        * Works completely offline

        ---
        """)

        with gr.Tabs():
            # Main TTS Tab
            with gr.Tab("🎵 Text-to-Speech"):
                with gr.Row():
                    with gr.Column(scale=2):
                        model_selector = gr.Dropdown(
                            label="Select Model",
                            choices=list(available_models.keys()),
                            value=list(available_models.keys())[0],
                            interactive=True
                        )

                        model_info = gr.Markdown(value="Select a model to see information")

                        text_input = gr.Textbox(
                            label="Text to synthesize",
                            placeholder="Enter text to convert to speech...",
                            lines=4
                        )

                        voice_selector = gr.Dropdown(
                            label="Voice",
                            choices=initial_voices,
                            value="Random"
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### Generation Settings")

                        temperature = gr.Slider(
                            0.1, 1.5, value=0.7,
                            label="Temperature"
                        )

                        top_p = gr.Slider(
                            0.5, 1.0, value=0.9,
                            label="Top-p"
                        )

                        rep_penalty = gr.Slider(
                            1.0, 2.0, value=1.1, step=0.05,
                            label="Repetition Penalty"
                        )

                        max_tokens = gr.Slider(
                            256, 4096, value=1024, step=128,
                            label="Max Tokens"
                        )

                generate_btn = gr.Button("🎵 Generate Speech", variant="primary")

                with gr.Row():
                    output_audio = gr.Audio(label="Generated Audio")
                    output_message = gr.Markdown()

            # Voice Cloning Tab
            with gr.Tab("👤 Voice Cloning"):
                gr.Markdown("""
                ### Create Custom Voice Profiles
                Upload a 5-15 second audio sample to create a custom voice profile.
                """)

                with gr.Row():
                    with gr.Column():
                        clone_model = gr.Dropdown(
                            label="Model for Voice Cloning",
                            choices=list(available_models.keys()),
                            value=list(available_models.keys())[0]
                        )

                        ref_audio = gr.Audio(
                            label="Reference Audio",
                            sources=["upload"],
                            type="filepath"
                        )

                        ref_text = gr.Textbox(
                            label="Reference Text (what's spoken in the audio)",
                            placeholder="Transcribe what is said in the audio..."
                        )

                        voice_name = gr.Textbox(
                            label="Voice Profile Name",
                            placeholder="e.g., my_voice, narrator_1"
                        )

                        clone_btn = gr.Button("💾 Save Voice Profile", variant="primary")

                        clone_message = gr.Markdown()

        # Event handlers
        model_selector.change(
            on_model_change,
            inputs=[model_selector],
            outputs=[model_info]
        )

        generate_btn.click(
            generate_tts,
            inputs=[
                text_input, model_selector, voice_selector,
                temperature, top_p, rep_penalty, max_tokens
            ],
            outputs=[output_audio, output_message]
        )

        clone_btn.click(
            create_voice_profile_fish_speech,
            inputs=[ref_audio, ref_text, voice_name, clone_model],
            outputs=[voice_selector, clone_message]
        )

        # Initialize model info
        demo.load(
            on_model_change,
            inputs=[model_selector],
            outputs=[model_info]
        )

    return demo


if __name__ == "__main__":
    try:
        ui = create_ui()
        ui.queue().launch(
            server_name="127.0.0.1",
            server_port=7860,
            show_api=False,
            ssr_mode=False
        )
    except Exception as e:
        log.error(f"Failed to launch UI: {e}")
        raise
