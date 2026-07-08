"""
Resample ONLY Punjabi audio files to 16kHz mono
Store ALL files in one flat folder
Structure:
Quality → Location → Punjabi → audio.wav

Output filename format:
index_quality_location_originalname.wav
"""

import torch
import torchaudio
from pathlib import Path
from tqdm import tqdm

# ================= CONFIG =================
INPUT_DIR = Path("./HRPs PICS Recording Quality")
OUTPUT_DIR = Path("./HRPs_PICS_16k_FLAT")
TARGET_SR = 16000
# ==========================================

OUTPUT_DIR.mkdir(exist_ok=True)


def resample_audio(input_path: Path, output_path: Path):
    try:
        waveform, sample_rate = torchaudio.load(str(input_path))

        # Convert stereo → mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Resample
        if sample_rate != TARGET_SR:
            resampler = torchaudio.transforms.Resample(
                sample_rate, TARGET_SR
            )
            waveform = resampler(waveform)

        torchaudio.save(
            str(output_path),
            waveform,
            TARGET_SR,
            encoding="PCM_S",
            bits_per_sample=16
        )

    except Exception as e:
        print(f"❌ Error processing {input_path}: {e}")


# ================= FIND ONLY PUNJABI FILES =================

wav_files = []

for file in INPUT_DIR.rglob("*.wav"):
    if "punjabi" in str(file).lower():
        wav_files.append(file)

for file in INPUT_DIR.rglob("*.WAV"):
    if "punjabi" in str(file).lower():
        wav_files.append(file)

if not wav_files:
    print("❌ No Punjabi WAV files found.")
    exit()

print(f"Found {len(wav_files)} Punjabi files\n")
print("Resampling + Flattening...\n")


# ================= PROCESS =================

for idx, input_file in enumerate(tqdm(wav_files)):

    parts = input_file.parts
    quality = parts[-4]
    location = parts[-3]

    clean_name = input_file.name.replace(" ", "_")

    new_name = f"{idx}_{quality}_{location}_{clean_name}"
    output_file = OUTPUT_DIR / new_name

    resample_audio(input_file, output_file)


print("\n" + "="*60)
print("✓ Resampling Complete!")
print(f"Saved in: {OUTPUT_DIR}")
print("="*60)
