"""
Evaluate Facebook MMS-1b-all (Punjabi adapter) on the local test split.
"""

import datetime
import torch
import pandas as pd
from transformers import Wav2Vec2ForCTC, AutoProcessor
import librosa
from jiwer import wer
from pathlib import Path
import os

# ===================== CONFIG =====================
TEST_CSV = "./dataset_splits/test/test_metadata.csv"
AUDIO_DIR = "./dataset_splits/test/audio"
MODEL_ID = "./mms_punjabi_finetuned"  # Use fine-tuned model
TARGET_LANG = "pan"  # Punjabi
timedate = timedate = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_CSV = "./results/mms_results{}.csv".format(timedate)


# ===================== SETUP ======================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading MMS-1b on {device}...")

# Check if it's a fine-tuned model or zero-shot
is_finetuned = os.path.exists(MODEL_ID) and os.path.isdir(MODEL_ID)

if is_finetuned:
    print("Loading fine-tuned model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to(device)
else:
    print("Loading zero-shot MMS-1b model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to(device)
    # Load Punjabi adapter for zero-shot
    processor.tokenizer.set_target_lang(TARGET_LANG)
    model.load_adapter(TARGET_LANG)

model.eval()


def resolve_audio_path(row, audio_dir: Path) -> Path:
    """Resolve audio path from row using common column names."""
    if "audio_path" in row and isinstance(row["audio_path"], str):
        return Path(row["audio_path"])
    if "filepath" in row and isinstance(row["filepath"], str):
        return audio_dir / row["filepath"]
    raise KeyError("CSV must have 'audio_path' or 'filepath' column")


def resolve_reference_text(row) -> str:
    """Resolve reference text from row using common column names."""
    for col in ("sentence", "RECORDED_TEXT", "text", "transcript"):
        if col in row and isinstance(row[col], str):
            return row[col]
    raise KeyError("CSV must have a text column like 'sentence' or 'RECORDED_TEXT'")


# ===================== LOAD DATA ==================
print(f"Loading test data from: {TEST_CSV}")
test_df = pd.read_csv(TEST_CSV)
print(f"✓ Loaded {len(test_df)} test samples")

predictions = []
references = []

# ===================== INFERENCE ==================
print("Starting evaluation...")
for _, row in test_df.iterrows():
    audio_path = resolve_audio_path(row, Path(AUDIO_DIR))
    reference_text = resolve_reference_text(row)

    if not audio_path.exists():
        continue

    # Load audio with librosa (resamples to 16kHz automatically)
    waveform, _ = librosa.load(str(audio_path), sr=16000)

    inputs = processor(
        waveform,
        sampling_rate=16000,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs).logits

    ids = torch.argmax(outputs, dim=-1)[0]
    transcription = processor.decode(ids)

    predictions.append(transcription)
    references.append(reference_text)

# ===================== METRICS ====================
# Calculate per-sample WER and exact matches (matching Drishti/evaluate_model.py method)
sample_wers = []
exact_matches = 0
for ref, pred in zip(references, predictions):
    sample_wer = wer(ref, pred) * 100
    sample_wers.append(sample_wer)
    if ref.strip() == pred.strip():
        exact_matches += 1

avg_wer = sum(sample_wers) / len(sample_wers) if sample_wers else 0
median_wer = sorted(sample_wers)[len(sample_wers) // 2] if sample_wers else 0
accuracy = (exact_matches / len(references) * 100) if references else 0
print(f"MMS-1b Avg.WER: {avg_wer:.2f}%")
print(f"MMS-1b Median WER: {median_wer:.2f}%")
print(f"Exact matches: {exact_matches}/{len(references)} ({accuracy:.2f}%)")

# ===================== SAVE =======================
Path("results").mkdir(exist_ok=True)
df_results = pd.DataFrame({"reference": references, "prediction": predictions, "wer": sample_wers})
df_results.to_csv(OUTPUT_CSV, index=False)
print(f"Saved results to: {OUTPUT_CSV}")
