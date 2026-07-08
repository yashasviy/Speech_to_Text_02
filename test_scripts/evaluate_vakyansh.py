"""
VAKYANSH Punjabi ASR - Testing Script
Saves Ground Truth, Prediction, WER to CSV
"""

import torch
import pandas as pd
from pathlib import Path
from datasets import Dataset, Audio
from transformers import AutoProcessor, AutoModelForCTC
import evaluate
from tqdm import tqdm
import datetime

# =====================================================
# PATHS
# =====================================================

TEST_CSV  = "./home/dr-sahambi/Speech_to_Text/dataset_splits/test/test_metadata.csv"
AUDIO_DIR_TEST = "./home/dr-sahambi/Speech_to_Text/dataset_splits/test/audio"
timedate = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_PATH = "./models/vakyansh_punjabi_finetuned"
OUTPUT_CSV = "./results/vakyansh_punjabi_test_results{}.csv".format(timedate)

# =====================================================
# DEVICE
# =====================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}")

# =====================================================
# LOAD DATASET
# =====================================================

def create_dataset(csv_path, audio_dir):
    df = pd.read_csv(csv_path)

    data = []
    for _, row in df.iterrows():
        audio_path = Path(audio_dir) / row["filepath"]

        if not audio_path.exists():
            continue

        data.append({
            "filepath": row["filepath"],
            "audio": str(audio_path),
            "text": row["RECORDED_TEXT"]
        })

    dataset = Dataset.from_list(data)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return dataset

print("\n📂 Loading test dataset...")
test_dataset = create_dataset(TEST_CSV, AUDIO_DIR_TEST)
print(f"Test samples: {len(test_dataset)}")

# =====================================================
# LOAD MODEL
# =====================================================

print("\n📥 Loading fine-tuned model...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForCTC.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# =====================================================
# WER
# =====================================================

wer_metric = evaluate.load("wer")

# =====================================================
# INFERENCE
# =====================================================

results = []

print("\n🚀 Running inference...\n")

for sample in tqdm(test_dataset):

    audio = sample["audio"]

    inputs = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt"
    )

    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    pred_ids = torch.argmax(logits, dim=-1)
    prediction = processor.batch_decode(pred_ids)[0].strip()

    ground_truth = sample["text"].strip()

    # Per-sample WER
    sample_wer = wer_metric.compute(
        predictions=[prediction],
        references=[ground_truth]
    )

    results.append({
        "filepath": sample["filepath"],
        "ground_truth": ground_truth,
        "prediction": prediction,
        "wer": round(sample_wer, 4)
    })

# =====================================================
# SAVE CSV
# =====================================================

df_results = pd.DataFrame(results)
df_results.to_csv(OUTPUT_CSV, index=False)

# =====================================================
# OVERALL WER
# =====================================================

overall_wer = wer_metric.compute(
    predictions=df_results["prediction"].tolist(),
    references=df_results["ground_truth"].tolist()
)

print("\n================================")
print(f"Overall WER: {overall_wer * 100:.2f}%")
print(f"Saved results to: {OUTPUT_CSV}")
print("================================\n")
