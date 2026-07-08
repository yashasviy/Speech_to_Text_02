"""
Evaluation Script - CPU Version (Slow but Reliable)
Use this when GPU has issues
"""

import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import pandas as pd
from pathlib import Path
import librosa
from tqdm import tqdm
from jiwer import wer
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_DIR = "./drishti_punjabi_asr_model"
TEST_CSV = "./dataset_splits/test/test_metadata.csv"
AUDIO_DIR = "./dataset_splits/test/audio"

# Use CPU to avoid GPU issues
USE_CPU = True  # Set to False to try GPU

MAX_SAMPLES = None  # set to e.g. 50 for quick test

# ============================================================================
# HELPERS
# ============================================================================

def get_timestamped_output_path(model_dir, results_dir="results"):
    """Create results/<model_name>_evaluation_<date>_<time>.csv"""
    os.makedirs(results_dir, exist_ok=True)
    model_name = Path(model_dir).name
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return str(Path(results_dir) / f"{model_name}_evaluation_{timestamp}.csv")


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_and_save_predictions(
    model_dir,
    test_csv,
    audio_dir,
    output_csv,
    max_samples=None,
    use_cpu=True
):
    print("\n" + "=" * 70)
    print("EVALUATION - PREDICTIONS VS GROUND TRUTH")
    print("=" * 70)

    # Force CPU if requested
    device = "cpu" if use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    
    if device == "cpu":
        print("\n⚠️  Running on CPU (slow but reliable)")
        print("   This will take longer but avoids GPU issues")
    
    # Load model + processor
    print(f"\n📥 Loading model from: {model_dir}")
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir)
    
    # Move to device
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded on {device}")

    # Load test CSV
    print(f"\n📂 Loading test data from: {test_csv}")
    df = pd.read_csv(test_csv)

    if max_samples:
        df = df.head(max_samples)
        print(f"⚠ Limited to {max_samples} samples")

    print(f"✓ Loaded {len(df)} test samples")

    results = []
    audio_dir = Path(audio_dir)

    print(f"\n🎤 Generating predictions...")
    if device == "cpu":
        print("   (Running on CPU - this will be slow but stable)\n")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Progress"):
        audio_path = audio_dir / row["filepath"]
        ground_truth = row["RECORDED_TEXT"]

        if not audio_path.exists():
            continue

        try:
            # Load audio
            audio, _ = librosa.load(str(audio_path), sr=16000)

            # Skip broken / silent audio
            if audio is None or len(audio) < 1600:
                raise ValueError("Audio too short")

            # Process audio
            inputs = processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt"
            )

            input_features = inputs.input_features.to(device)

            # Generate prediction
            with torch.no_grad():
                predicted_ids = model.generate(
                    input_features,
                    max_length=448
                )

            prediction = processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0]

            # Calculate WER
            sample_wer = wer(ground_truth, prediction) * 100
            is_correct = prediction.strip() == ground_truth.strip()

            results.append({
                "filename": row["filepath"],
                "ground_truth": ground_truth,
                "prediction": prediction,
                "wer": round(sample_wer, 2),
                "correct": is_correct,
            })

        except Exception as e:
            results.append({
                "filename": row["filepath"],
                "ground_truth": ground_truth,
                "prediction": "ERROR",
                "wer": 100.0,
                "correct": False,
            })

    # Save CSV
    print(f"\n💾 Saving results to: {output_csv}")
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False, encoding="utf-8")

    # Summary
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    total = len(results_df)
    correct = results_df["correct"].sum()
    accuracy = 100 * correct / total if total else 0
    avg_wer = results_df["wer"].mean()

    print(f"\nTotal samples: {total}")
    print(f"Exact matches: {correct} ({accuracy:.2f}%)")
    print(f"Average WER: {avg_wer:.2f}%")

    # Show examples
    print(f"\n📝 Sample Predictions:")
    for idx, row in results_df.head(3).iterrows():
        if row['prediction'] != 'ERROR':
            print(f"\n{idx+1}. Ground Truth: {row['ground_truth']}")
            print(f"   Prediction:   {row['prediction']}")
            print(f"   WER: {row['wer']:.1f}% | Match: {'✓' if row['correct'] else '✗'}")

    print("\n✅ Evaluation complete!")
    print("=" * 70 + "\n")

    return results_df


# ============================================================================
# MODES
# ============================================================================

def quick_evaluation(num_samples=10, use_cpu=True):
    print("\n🧪 QUICK EVALUATION MODE (CPU)")
    output_csv = get_timestamped_output_path(MODEL_DIR, "results/quick")
    return evaluate_and_save_predictions(
        MODEL_DIR,
        TEST_CSV,
        AUDIO_DIR,
        output_csv,
        max_samples=num_samples,
        use_cpu=use_cpu
    )


def full_evaluation(use_cpu=True):
    print("\n📊 FULL EVALUATION MODE")
    output_csv = get_timestamped_output_path(MODEL_DIR, "results")
    return evaluate_and_save_predictions(
        MODEL_DIR,
        TEST_CSV,
        AUDIO_DIR,
        output_csv,
        max_samples=MAX_SAMPLES,
        use_cpu=use_cpu
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "quick":
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            quick_evaluation(n, use_cpu=USE_CPU)
        elif sys.argv[1] == "full":
            full_evaluation(use_cpu=USE_CPU)
        elif sys.argv[1] == "gpu":
            # Try GPU (risky if GPU is having issues)
            print("\n⚠️  Attempting GPU evaluation...")
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            quick_evaluation(n, use_cpu=False)
        else:
            print("Usage:")
            print("  python evaluate_cpu.py quick [num_samples]  # CPU (safe)")
            print("  python evaluate_cpu.py full                 # Full on CPU")
            print("  python evaluate_cpu.py gpu [num_samples]    # Try GPU")
    else:
        print("\n" + "="*70)
        print("MODEL EVALUATION TOOL (CPU VERSION - RELIABLE)")
        print("="*70)
        print("\nThis runs on CPU to avoid GPU issues.")
        print("It's slower but always works.")
        print("\n1. Quick test (10 samples on CPU)")
        print("2. Full evaluation (all samples on CPU)")
        print("3. Try GPU (risky if GPU has issues)")
        choice = input("\nSelect option (1/2/3): ").strip()
        
        if choice == "1":
            quick_evaluation(use_cpu=True)
        elif choice == "2":
            full_evaluation(use_cpu=True)
        elif choice == "3":
            quick_evaluation(use_cpu=False)
        else:
            print("Invalid choice")