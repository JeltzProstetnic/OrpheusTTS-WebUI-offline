#!/usr/bin/env python3

"""
Audio Transcriber for Orpheus TTS WebUI - Large-v3 Only
======================================================

Provides offline audio transcription using faster-whisper-large-v3 model
for both English and German languages.
"""

import logging
import os
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
from faster_whisper import WhisperModel

log = logging.getLogger("orpheus_ui.transcriber")


class AudioTranscriber:
    """
    Audio transcription service using faster-whisper-large-v3.
    Single multilingual model supporting English and German.
    """

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model = None  # Single model instance
        self.model_dir = Path("checkpoints/whisper_models")
        self.model_dir.mkdir(exist_ok=True)

        # Single model configuration
        self.model_config = {
            "model_path": self.model_dir, # / "faster-whisper-large-v3",
            "model_name": "Systran/faster-whisper-large-v3",  # Hugging Face model ID
            "model_size": "large-v3"  # For auto-download fallback
        }

        # Supported languages
        self.supported_languages = {
            "en": "English",
            "de": "German"
        }

    def ensure_model_downloaded(self) -> str:
        """
        Ensure the faster-whisper-large-v3 model is available locally.
        Returns the model path to use.
        """
        local_path = self.model_config["model_path"]

        log.info("Trying to load Local model at " + str(self.model_config["model_path"]))

        if local_path.exists() and any(local_path.iterdir()):
            log.info(f"Using local faster-whisper-large-v3 model: {local_path}")
            return str(local_path)
        else:
            log.info("Local model not found, will use auto-download")
            # Return the Hugging Face model ID for auto-download
            return self.model_config["model_name"]

    def load_model(self) -> WhisperModel:
        """
        Load the faster-whisper-large-v3 model.
        Model is cached to avoid reloading.
        """
        if self.model is not None:
            return self.model

        model_path = self.ensure_model_downloaded()

        try:
            log.info(f"Loading faster-whisper-large-v3 model: {model_path}")

            # Load model with optimized settings # needs CUDnn -> depencency hell, need to learn how this works
            #self.model = WhisperModel(
            #    model_path,
            #    device=self.device,
            #    device_index=0,  # Single GPU index
            #    compute_type="float16" if self.device == "cuda" else "float32",
            #)

            # Load model with CPU-only settings
            self.model = WhisperModel(
                model_path,
                device="cpu",  # Force CPU to avoid CUDNN issues
                compute_type="int8",  # Use int8 for better CPU performance
                cpu_threads=4,  # Use multiple CPU threads
                num_workers=1,
                download_root=str(self.model_dir)
            )

            log.info(f"faster-whisper-large-v3 model loaded successfully on {self.device}")
            return self.model

        except Exception as e:
            log.error(f"Failed to load faster-whisper-large-v3 model: {e}")
            # Try with minimal arguments as fallback
            try:
                log.info("Trying with minimal constructor arguments...")
                self.model = WhisperModel(
                    model_path,
                    device=self.device,
                    compute_type="float16" if self.device == "cuda" else "float32"
                )
                log.info("Model loaded successfully with minimal arguments")
                return self.model
            except Exception as e2:
                log.error(f"Fallback loading also failed: {e2}")
            raise RuntimeError(f"Could not load Whisper model: {e}")

    def transcribe_audio(self, audio_path: str, language: str = "auto") -> Tuple[str, float]:
        """
        Transcribe audio file using faster-whisper-large-v3.

        Args:
            audio_path: Path to the audio file
            language: Language code ("en", "de", or "auto" for auto-detection)

        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        model = self.load_model()

        # Handle language parameter
        whisper_language = None
        if language != "auto" and language in self.supported_languages:
            whisper_language = language

        try:
            start_time = time.perf_counter()
            log.info(f"Transcribing audio: {audio_path} (language: {language})")

            # Transcribe with faster-whisper-large-v3
            segments, info = model.transcribe(
                audio_path,
                language=whisper_language,  # None for auto-detection
                beam_size=1, # 5, # 5 is for GPU
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,  # Voice activity detection
                vad_parameters=dict(
                    min_silence_duration_ms=1000,
                    speech_pad_ms=400
                ),
                word_timestamps=False,  # Disable for faster processing
                initial_prompt=None
            )

            # Combine all segments into a single transcript
            transcript_parts = []

            for segment in segments:
                transcript_parts.append(segment.text.strip())

            transcript = " ".join(transcript_parts).strip()

            # Calculate processing metrics
            processing_time = time.perf_counter() - start_time
            confidence = getattr(info, 'language_probability', 0.9)
            detected_language = getattr(info, 'language', 'unknown')

            log.info(f"Transcription completed in {processing_time:.2f}s")
            log.info(f"Detected language: {detected_language} (confidence: {confidence:.3f})")

            if not transcript:
                transcript = "[No speech detected]"
                confidence = 0.0

            # Validate detected language matches requested (if not auto)
            if language != "auto" and detected_language != language:
                log.warning(f"Language mismatch: requested {language}, detected {detected_language}")
                confidence *= 0.8  # Reduce confidence for mismatch

            return transcript, confidence

        except Exception as e:
            log.error(f"Transcription failed: {e}")
            return f"[Transcription error: {str(e)}]", 0.0

    def get_supported_languages(self) -> list:
        """Return list of supported language codes."""
        return list(self.supported_languages.keys())

    def get_language_name(self, code: str) -> str:
        """Convert language code to human-readable name."""
        return self.supported_languages.get(code, code.upper())

    def get_model_info(self) -> dict:
        """Return information about the loaded model."""
        return {
            "model_name": "faster-whisper-large-v3",
            "model_size": "large-v3",
            "parameters": "1550M",
            "languages": list(self.supported_languages.values()),
            "device": self.device,
            "local_path": str(self.model_config["model_path"]),
            "hf_model_id": self.model_config["model_name"]
        }


# Global transcriber instance
_transcriber: Optional[AudioTranscriber] = None


def get_transcriber() -> AudioTranscriber:
    """Get or create the global transcriber instance."""
    global _transcriber
    if _transcriber is None:
        _transcriber = AudioTranscriber()
    return _transcriber


def download_model_manual():
    """
    Helper function to manually download the model.
    Can be called from setup scripts.
    """
    transcriber = AudioTranscriber()
    model_path = transcriber.model_config["model_path"]

    if model_path.exists() and any(model_path.iterdir()):
        print(f"Model already exists at: {model_path}")
        return str(model_path)

    print("Downloading faster-whisper-large-v3 model...")
    try:
        # This will trigger the download
        model = transcriber.load_model()
        print(f"Model downloaded and cached successfully!")
        return str(model_path)
    except Exception as e:
        print(f"Failed to download model: {e}")
        raise


if __name__ == "__main__":
    # Test the transcriber
    transcriber = get_transcriber()
    print("Model info:", transcriber.get_model_info())
    print("Supported languages:", transcriber.get_supported_languages())
