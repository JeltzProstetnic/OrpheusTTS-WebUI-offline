import torch
import librosa
import numpy as np
from snac import SNAC
from pathlib import Path
import tempfile
import os


class VoiceCloner:
    def __init__(self, device="cuda"):
        self.device = device
        # Use 24kHz SNAC model for speech (recommended for Orpheus)
        self.snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    def encode_reference_audio(self, audio_path, transcript=""):
        """Convert reference audio to SNAC tokens for voice cloning"""
        try:
            # Load and preprocess audio
            audio_array, sample_rate = librosa.load(audio_path, sr=24000, mono=True)

            # Normalize audio
            audio_array = audio_array / np.max(np.abs(audio_array))

            # Convert to tensor
            waveform = torch.from_numpy(audio_array).unsqueeze(0).unsqueeze(0).to(self.device)

            # Encode with SNAC
            with torch.inference_mode():
                codes = self.snac_model.encode(waveform)

            # Format codes for Orpheus (specific token structure)
            all_codes = []
            for i in range(codes[0].shape[1]):
                # SNAC hierarchical token structure for voice cloning
                all_codes.append(codes[0][0][i].item() + 128266)
                if len(codes) > 1:
                    all_codes.append(codes[1][0][min(i * 2, codes[1].shape[2] - 1)].item() + 128266 + 4096)
                if len(codes) > 2:
                    all_codes.append(codes[2][0][min(i * 4, codes[2].shape[2] - 1)].item() + 128266 + (2 * 4096))

            return all_codes, transcript

        except Exception as e:
            print(f"Error encoding reference audio: {e}")
            return None, transcript

    def create_voice_prompt(self, reference_codes, reference_transcript, target_text, voice_name="custom"):
        """Create a prompt for voice cloning with reference"""
        if reference_codes is None:
            return f"{voice_name}: {target_text}"

        # Convert codes to token string for prompt
        code_tokens = " ".join([f"<custom_token_{code}>" for code in reference_codes[:50]])  # Limit length

        # Create voice cloning prompt structure
        cloning_prompt = f"<custom_token_3><|begin_of_text|>{voice_name}: {reference_transcript}<custom_token_4>{code_tokens}<custom_token_5>{voice_name}: {target_text}<|eot_id|>"

        return cloning_prompt

    def save_voice_profile(self, codes, transcript, voice_name, profile_dir="./voice_profiles"):
        """Save voice profile for reuse"""
        profile_path = Path(profile_dir)
        profile_path.mkdir(exist_ok=True)

        profile_file = profile_path / f"{voice_name}.json"

        import json
        profile_data = {
            "codes": codes,
            "transcript": transcript,
            "voice_name": voice_name
        }

        with open(profile_file, 'w') as f:
            json.dump(profile_data, f)

        return str(profile_file)

    def load_voice_profile(self, voice_name, profile_dir="./voice_profiles"):
        """Load saved voice profile"""
        profile_file = Path(profile_dir) / f"{voice_name}.json"

        if profile_file.exists():
            import json
            with open(profile_file, 'r') as f:
                profile_data = json.load(f)
            return profile_data["codes"], profile_data["transcript"]

        return None, None
