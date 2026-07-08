import pandas as pd
from pathlib import Path
from datetime import datetime

# ===================== CONFIG =====================
INPUT_CSV = "/home/dr-sahambi/Speech_to_Text/results/hf_model/DrishtiSharma_whisper-large-v2-punjabi-700-steps_evaluation_2026-02-01_19-37-26.csv"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ===================== LOAD DATA ==================
df = pd.read_csv(INPUT_CSV)

# Ensure WER column is numeric
df['wer'] = pd.to_numeric(df['wer'], errors='coerce')
df = df.dropna(subset=['wer'])

# ===================== METRICS ====================
mean_wer = df['wer'].mean()
median_wer = df['wer'].median()
total_samples = len(df)
exact_matches = df['correct'].sum()
accuracy = (exact_matches / total_samples) * 100 if total_samples > 0 else 0

# ===================== TIMESTAMP ==================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# ===================== SAVE SUMMARY ===============
summary_df = pd.DataFrame([{
    "timestamp": timestamp,
    "total_samples": total_samples,
    "mean_wer": round(mean_wer, 2),
    "median_wer": round(median_wer, 2),
    "exact_matches": int(exact_matches),
    "accuracy_percent": round(accuracy, 2)
}])

summary_path = RESULTS_DIR / f"wer_summary_{timestamp}.csv"
summary_df.to_csv(summary_path, index=False)

# ===================== PRINT ======================
print("=" * 50)
print("WER EVALUATION SUMMARY")
print("=" * 50)
print(f"Total samples : {total_samples}")
print(f"Mean WER      : {mean_wer:.2f}%")
print(f"Median WER    : {median_wer:.2f}%")
print(f"Accuracy      : {accuracy:.2f}%")
print(f"\n📁 Saved summary to:\n{summary_path.resolve()}")
print("=" * 50)
