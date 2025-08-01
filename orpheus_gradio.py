#!/usr/bin/env python3
"""
Offline Orpheus-TTS WebUI with Zero-Shot Voice Cloning
=====================================================

• Standard TTS generation (short text & long-form)
• Reference-audio upload ➜ custom voice profile
• Profiles are persisted in ./voice_profiles and are selectable like the built-in voices
• Works fully offline / air-gapped (respects the env-vars set in launch_offline.sh)
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import wave
from pathlib import Path
from typing import List

import gradio as gr
import torch
from orpheus_tts import OrpheusModel

# Import our new transcription service
from audio_transcriber import get_transcriber

# ------------- Logging ----------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)7s │ %(message)s",
)
log = logging.getLogger("orpheus_ui")

# ------------- Constants --------------------------------------------------
MODEL_SR = 24_000
DEFAULT_MODEL_ID = "checkpoints/orpheus-3b-0.1-ft"
PROFILE_DIR = Path("voice_profiles")
PROFILE_DIR.mkdir(exist_ok=True)

# built-in voices shipped with finetune-prod (English variant)
BUILTIN_VOICES = ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"]

# Supported transcription languages
TRANSCRIPTION_LANGUAGES = [
    ("English", "en"),
    ("German", "de")
]

# ------------- Global state ----------------------------------------------
_model: OrpheusModel | None = None

log.info("Gradio Version="+gr.__version__)

# ------------- Voice-cloning helper --------------------------------------
class VoiceCloner:
    """
    Very small wrapper around hubertsiuzdak/snac_24khz for reference-audio embedding.
    """

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        from snac import SNAC  # local import to keep env clean

        log.info("Loading SNAC voice-encoder on %s …", device)
        self.device = device
        self.snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    # ---------- reference audio ➜ discrete codes -------------------------
    def encode(self, wav_path: str | Path) -> List[int]:
        import librosa
        import numpy as np

        audio, _sr = librosa.load(str(wav_path), sr=24_000, mono=True)
        audio = audio / np.max(np.abs(audio))
        tensor = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            codes_multi = self.snac.encode(tensor)  # tuple of 3 codebooks

        codes: List[int] = []
        # For debugging - can be removed in production
        print(f"Number of codebooks: {len(codes_multi)}")
        for idx, codebook in enumerate(codes_multi):
            print(f"Codebook {idx} shape: {codebook.shape}")

        # SNAC 24kHz returns 3 codebooks with different temporal rates: 12, 23, 47 Hz
        # Based on Orpheus configuration with 8192 token vocabulary
        num_base_tokens = codes_multi[0].shape[1]  # Base temporal dimension

        for i in range(num_base_tokens):
            # Base level codebook (12 Hz rate)
            # Offset by 128_266 to fit within Orpheus vocabulary range
            codes.append(int(codes_multi[0][0, i]) + 128_266)

            # Second level codebook (23 Hz rate, ~2x base rate)
            if len(codes_multi) > 1:
                # Access correct dimension [1] not [2] - SNAC outputs 2D tensors (batch, time)
                second_idx = min(i * 2, codes_multi[1].shape[1] - 1)
                codes.append(
                    int(codes_multi[1][0, second_idx])
                    + 128_266 + 4_096  # Additional offset for second level
                )

            # Third level codebook (47 Hz rate, ~4x base rate)
            if len(codes_multi) > 2:
                # Access correct dimension [1] not [2] - SNAC outputs 2D tensors (batch, time)
                third_idx = min(i * 4, codes_multi[2].shape[1] - 1)
                codes.append(
                    int(codes_multi[2][0, third_idx])
                    + 128_266 + 8_192  # Additional offset for third level
                )
        return codes

    # ---------- serialization helpers ----------------------------------
    @staticmethod
    def _profile_path(voice_name: str) -> Path:
        return PROFILE_DIR / f"{voice_name}.txt"

    def save_profile(
        self, voice_name: str, codes: List[int], transcript: str = ""
    ) -> None:
        with self._profile_path(voice_name).open("w") as f:
            f.write(transcript + "\n")
            f.write(" ".join(map(str, codes)))

    def load_all_profiles(self) -> dict[str, tuple[list[int], str]]:
        profiles: dict[str, tuple[list[int], str]] = {}
        for f in PROFILE_DIR.glob("*.txt"):
            voice = f.stem
            codes_str = f.read_text().splitlines()
            transcript = codes_str[0] if codes_str else ""
            codes = list(map(int, codes_str[1].split())) if len(codes_str) > 1 else []
            if codes:
                profiles[voice] = (codes, transcript)
        return profiles


cloner = VoiceCloner()


# ------------- NEW: Auto-transcription functions -------------------------

def auto_transcribe_audio(
        audio_file: str | None,
        language: str,
) -> tuple[str, str]:
    """
    Auto-transcribe uploaded audio using faster-whisper.

    Returns:
        tuple: (transcribed_text, status_message)
    """
    if not audio_file:
        return "", "⚠️ Please upload an audio file first."

    if not os.path.exists(audio_file):
        return "", "⚠️ Audio file not found."

    try:
        transcriber = get_transcriber()
        log.info(f"Auto-transcribing audio: {audio_file} (language: {language})")

        start_time = time.perf_counter()
        transcript, confidence = transcriber.transcribe_audio(audio_file, language)
        duration = time.perf_counter() - start_time

        status = f"✅ Transcribed in {duration:.1f}s (confidence: {confidence:.1%})"

        if confidence < 0.5:
            status += " ⚠️ Low confidence - please verify accuracy"

        return transcript, status

    except Exception as e:
        log.error(f"Auto-transcription failed: {e}")
        return "", f"❌ Transcription failed: {str(e)}"

# ------------- Model load -------------------------------------------------
def load_model(model_id: str = DEFAULT_MODEL_ID):
    global _model
    if _model is None:
        log.info("Loading Orpheus model: %s", model_id)
        _model = OrpheusModel(model_name=model_id)
    return _model


# ------------- Utility ----------------------------------------------------
def _write_stream_to_wav(
    audio_stream, wav_path: str | Path, sr: int = MODEL_SR
) -> float:
    """Save generator<bytes> to wav, return seconds of audio."""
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


# ---------------- Short-form generation -----------------------------------
def generate_clip(
    text: str,
    voice: str,
    temperature: float,
    top_p: float,
    rep_penalty: float,
    max_tokens: int,
):
    if not text.strip():
        return None, "✋ Please enter some text."

    mdl = load_model()
    start = time.perf_counter()
    stream = mdl.generate_speech(
        prompt=text,
        voice=voice,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=rep_penalty,
        max_tokens=max_tokens,
    )
    wav_out = Path(f"output_{int(time.time())}.wav")
    duration = _write_stream_to_wav(stream, wav_out)
    msg = f"✅ Generated {duration:.2f}s audio in {time.perf_counter()-start:.1f}s."
    return str(wav_out), msg


# ---------------- Long-form helper ----------------------------------------
_sentence_split = re.compile(r"(?<=[.!?])\s+")


def _chunk_text(txt: str, max_len: int = 300) -> List[str]:
    txt = re.sub(r"\s+", " ", txt)
    sentences = _sentence_split.split(txt)
    out, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) > max_len and cur:
            out.append(cur.strip())
            cur = s
        else:
            cur += " " + s if cur else s
    if cur:
        out.append(cur.strip())
    return out


async def _generate_chunk_async(
    chunk: str, voice: str, params: dict, idx: int, tmpdir: Path, sem: asyncio.Semaphore
):
    async with sem:
        mdl = load_model()
        loop = asyncio.get_running_loop()
        stream = await loop.run_in_executor(
            None,
            lambda: mdl.generate_speech(chunk, voice=voice, **params),
        )
        wav_fp = tmpdir / f"chunk_{idx}.wav"
        _write_stream_to_wav(stream, wav_fp)
        return wav_fp


def generate_long_form(
    text: str,
    voice: str,
    temperature: float,
    top_p: float,
    rep_penalty: float,
    max_tokens: int,
    chunk_batch: int,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
):
    if not text.strip():
        return None, "✋ Please paste some text."

    tmpdir = Path(f"longform_{int(time.time())}")
    tmpdir.mkdir(exist_ok=True)

    chunks = _chunk_text(text)
    params = dict(
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=rep_penalty,
        max_tokens=max_tokens,
    )

    async def runner():
        sem = asyncio.Semaphore(chunk_batch)
        tasks = [
            _generate_chunk_async(c, voice, params, i, tmpdir, sem)
            for i, c in enumerate(chunks)
        ]
        wav_parts = await asyncio.gather(*tasks)
        # concat
        out_fp = tmpdir.with_suffix(".wav")
        with wave.open(str(out_fp), "wb") as out_w:
            out_w.setnchannels(1)
            out_w.setsampwidth(2)
            out_w.setframerate(MODEL_SR)
            for fp in sorted(wav_parts, key=lambda p: int(p.stem.split("_")[1])):
                with wave.open(str(fp), "rb") as w:
                    out_w.writeframes(w.readframes(w.getnframes()))
        # cleanup
        for fp in wav_parts:
            fp.unlink(missing_ok=True)
        tmpdir.rmdir()
        return str(out_fp)

    out_file = asyncio.run(runner())
    return out_file, f"✅ Finished. Saved to {out_file}"


# ------------- Voice-profile routes --------------------------------------
def _refresh_voice_list() -> List[str]:
    profiles = cloner.load_all_profiles()
    return BUILTIN_VOICES + sorted(profiles.keys())


def create_voice_profile(
    ref_audio: tuple[int, list] | str | None,
    ref_text: str,
    custom_name: str,
):
    if ref_audio is None:
        return (
            gr.Dropdown(),
            "⚠️ Please upload reference audio.",
        )
    if not custom_name.strip():
        return gr.Dropdown(), "⚠️ Enter a name for the voice."

    # When type='filepath', gr.Audio returns a string path:
    if isinstance(ref_audio, str):
        wav_path = ref_audio
    else:  # if numpy (type="numpy") – save temp wav
        import soundfile as sf

        sr, arr = ref_audio
        wav_path = f"tmp_{int(time.time())}.wav"
        sf.write(wav_path, arr, sr)

    codes = cloner.encode(wav_path)
    cloner.save_profile(custom_name, codes, ref_text)
    voices = _refresh_voice_list()
    log.info("Saved profile %s (%d codes).", custom_name, len(codes))

    # Clean temp file if created
    if not isinstance(ref_audio, str):
        Path(wav_path).unlink(missing_ok=True)

    return (
        gr.Dropdown(choices=voices, value=custom_name),
        f"✅ Voice “{custom_name}” saved. You can now select it in the voice list.",
    )


# ------------- UI ---------------------------------------------------------
def create_ui() -> gr.Blocks:
    voices_initial = _refresh_voice_list()

    with gr.Blocks(
        title="Offline Orpheus TTS with Voice Cloning",
        theme=gr.themes.Default(),
    ) as demo:
        gr.Markdown(
            """
# 🗣️ Orpheus TTS (Offline)

**Features**

* Short-form & long-form TTS  
* Zero-shot voice cloning from a short reference clip  
* Works completely offline (vLLM + SNAC)  
* **NEW**: Auto-transcription of reference audio (English/German)

___
""",
            elem_id="title",
        )

        with gr.Tabs():
            # --- TTS tab -------------------------------------------------
            with gr.Tab("Standard TTS"):
                txt_prompt = gr.Textbox(
                    label="Input text",
                    placeholder="Enter something for Orpheus to read…",
                    lines=4,
                )
                with gr.Row():
                    dd_voice = gr.Dropdown(
                        label="Voice",
                        choices=voices_initial,
                        value=voices_initial[0],
                    )
                    temp = gr.Slider(0.1, 1.5, value=0.7, label="Temperature")
                    topp = gr.Slider(0.5, 1.0, value=0.9, label="Top-p")
                rep_pen = gr.Slider(
                    1.05, 2.0, value=1.1, step=0.05, label="Repetition penalty"
                )
                max_tok = gr.Slider(256, 4096, value=1024, step=128, label="Max tokens")

                btn_gen = gr.Button("Generate", variant="primary")
                out_audio = gr.Audio(label="Result", interactive=False)
                out_msg = gr.Markdown()

                btn_gen.click(
                    generate_clip,
                    inputs=[txt_prompt, dd_voice, temp, topp, rep_pen, max_tok],
                    outputs=[out_audio, out_msg],
                )

            # --- Long-form tab -----------------------------------------
            with gr.Tab("Long-form TTS"):
                long_txt = gr.Textbox(
                    label="Long text (essay / chapter…)",
                    lines=12,
                    placeholder="Paste long form content here…",
                )
                with gr.Row():
                    lf_voice = gr.Dropdown(
                        label="Voice",
                        choices=voices_initial,
                        value=voices_initial[0],
                    )
                    batch = gr.Slider(
                        1, 8, value=4, step=1, label="Parallel chunk batch size"
                    )
                ltemp = gr.Slider(0.1, 1.5, value=0.7, label="Temperature")
                ltopp = gr.Slider(0.5, 1.0, value=0.9, label="Top-p")
                lrep = gr.Slider(
                    1.05, 2.0, value=1.1, step=0.05, label="Repetition penalty"
                )
                ltok = gr.Slider(512, 8192, value=4096, step=256, label="Max tokens")

                btn_long = gr.Button("Generate long-form", variant="primary")
                lf_audio = gr.Audio(label="Result", interactive=False)
                lf_msg = gr.Markdown()

                btn_long.click(
                    generate_long_form,
                    inputs=[long_txt, lf_voice, ltemp, ltopp, lrep, ltok, batch],
                    outputs=[lf_audio, lf_msg],
                )

            # --- Voice-cloning tab -------------------------------------
            with gr.Tab("Voice Cloning"):
                gr.Markdown(
                    """
### 1 ▪ Upload 5–10 s of clean speech
### 2 ▪ **Choose language** and click **"Auto-Transcribe"** to auto-fill transcript
### 3 ▪ Or manually enter the transcript (optional but recommended)  
### 4 ▪ Name your new voice and **Save**
"""
                )

                ref_audio = gr.Audio(
                    label="Reference audio",
                    sources=["upload"],
                    type="filepath",
                    interactive=True,
                )

                # NEW: Auto-transcription controls
                with gr.Row():
                    transcribe_lang = gr.Dropdown(
                        label="Transcription Language",
                        choices=TRANSCRIPTION_LANGUAGES,
                        value="en",
                        interactive=True,
                    )
                    btn_transcribe = gr.Button(
                        "🎤 Auto-Transcribe",
                        variant="secondary",
                        size="sm"
                    )

                # Status message for transcription
                transcribe_status = gr.Markdown(
                    value="💡 Upload audio and click 'Auto-Transcribe' to auto-fill the transcript field below."
                )

                ref_text = gr.Textbox(
                    label="Transcript (optional but recommended)",
                    placeholder="Exact words spoken in the clip…",
                    lines=3,
                )
                voice_name = gr.Textbox(
                    label="Voice profile name",
                    placeholder="e.g. john_custom, narrator_female",
                )

                btn_save = gr.Button("Save voice profile", variant="primary")
                save_msg = gr.Markdown()

                # Wire up the auto-transcription functionality
                btn_transcribe.click(
                    auto_transcribe_audio,
                    inputs=[ref_audio, transcribe_lang],
                    outputs=[ref_text, transcribe_status],
                )

                # We'll update *all* dropdowns when a new profile is added
                def _update_dd(new_choices, val):
                    return gr.Dropdown(choices=new_choices, value=val)

                btn_save.click(
                    create_voice_profile,
                    inputs=[ref_audio, ref_text, voice_name],
                    outputs=[dd_voice, save_msg],
                )
                #btn_save.click(
                #    lambda *_: _refresh_voice_list(),
                #    None,
                #    lf_voice,
                #)

        gr.Markdown(
            "<small>© 2025 Your-Offline-Fork | No telemetry, no internet calls</small>"
        )

    return demo


# ------------- Main -------------------------------------------------------
if __name__ == "__main__":
    ui = create_ui()
    # Disable SSR to avoid the blank-page bug in Gradio 5.36+
    ui.queue().launch(show_api=False, ssr_mode=False)
