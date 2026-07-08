"""
Evaluation Script for Hugging Face Model
Tests: DrishtiSharma/whisper-large-v2-punjabi-700-steps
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

# Hugging Face model
HF_MODEL_NAME = "DrishtiSharma/whisper-large-v2-punjabi-700-steps"

# Your test data
TEST_CSV = "./dataset_splits/test/test_metadata.csv"
AUDIO_DIR = "./dataset_splits/test/audio"

MAX_SAMPLES = None  # Set to small number for quick test

# ============================================================================
# HELPERS
# ============================================================================

def get_timestamped_output_path(model_name, results_dir="results/hf_model"):
    """Create results directory with timestamp"""
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_name = model_name.replace("/", "_")
    return str(Path(results_dir) / f"{safe_name}_evaluation_{timestamp}.csv")


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_hf_model(
    model_name,
    test_csv,
    audio_dir,
    output_csv,
    max_samples=None,
    use_cpu=False
):
    print("\n" + "=" * 70)
    print("EVALUATION - HUGGING FACE MODEL")
    print("=" * 70)
    print(f"\nModel: {model_name}")

    device = "cpu" if use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    
    if device == "cpu":
        print("\n⚠️  Running on CPU (slower but reliable)")
    else:
        print(f"\n✓ Using GPU: {torch.cuda.get_device_name(0)}")

    # Load from Hugging Face
    print(f"\n📥 Downloading model from Hugging Face...")
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float32 if device == "cpu" else torch.float16
    )
    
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

    print(f"\n🎤 Generating predictions...\n")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Progress"):
        audio_path = audio_dir / row["filepath"]
        ground_truth = row["RECORDED_TEXT"]

        if not audio_path.exists():
            continue

        try:
            # Load audio
            audio, _ = librosa.load(str(audio_path), sr=16000)

            if len(audio) < 1600:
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
                if device == "cuda":
                    with torch.cuda.amp.autocast():
                        predicted_ids = model.generate(
                            input_features,
                            # language="pa",  # Punjabi
                            # task="transcribe",
                        )
                else:
                    predicted_ids = model.generate(
                        input_features,
                        # language="pa",
                        # task="transcribe",
                    )

            # Decode and clean prediction
            prediction = processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True  # Remove special tokens
            )[0]
            
            # Additional cleanup: remove any remaining special tokens
            prediction = prediction.replace("<|startoftranscript|>", "")
            prediction = prediction.replace("<|pa|>", "")
            prediction = prediction.replace("<|transcribe|>", "")
            prediction = prediction.replace("<|notimestamps|>", "")
            prediction = prediction.strip()

            # Calculate WER
            sample_wer = wer(ground_truth, prediction) * 100
            is_correct = prediction.strip() == ground_truth.strip()

            results.append({
                "filename": row["filepath"],
                "ground_truth": ground_truth,
                "prediction": prediction,
                "wer": round(sample_wer, 2),
                "correct": is_correct,
                "dialect": row.get("DIALECT", ""),
                "gender": row.get("GENDER", ""),
            })

        except Exception as e:
            results.append({
                "filename": row["filepath"],
                "ground_truth": ground_truth,
                "prediction": f"ERROR: {str(e)}",
                "wer": 100.0,
                "correct": False,
                "dialect": row.get("DIALECT", ""),
                "gender": row.get("GENDER", ""),
            })

        # Clear cache periodically
        if device == "cuda" and (idx + 1) % 10 == 0:
            torch.cuda.empty_cache()

    # Save CSV
    print(f"\n💾 Saving results to: {output_csv}")
    
    if not results:
        print("❌ No results to save!")
        return None
        
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False, encoding="utf-8")

    # Summary
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    total = len(results_df)
    errors = len(results_df[results_df['prediction'].str.startswith('ERROR', na=False)])
    successful = total - errors
    correct = results_df["correct"].sum()
    accuracy = 100 * correct / successful if successful else 0
    avg_wer = results_df[results_df['wer'] < 100]['wer'].mean()

    print(f"\nTotal samples: {total}")
    print(f"Successful: {successful}")
    print(f"Errors: {errors}")
    print(f"Exact matches: {correct} ({accuracy:.2f}%)")
    print(f"Average WER: {avg_wer:.2f}%")

    # Per-dialect if available
    if 'dialect' in results_df.columns and not results_df['dialect'].isna().all():
        print(f"\n📊 Per-Dialect WER:")
        valid_preds = results_df[results_df['wer'] < 100]
        if len(valid_preds) > 0:
            dialect_wer = valid_preds.groupby('dialect')['wer'].mean()
            for dialect, wer_val in dialect_wer.items():
                print(f"   {dialect}: {wer_val:.2f}%")

    # Show examples
    print(f"\n📝 Sample Predictions:")
    valid_results = results_df[~results_df['prediction'].str.startswith('ERROR', na=False)]
    for i, row in valid_results.head(5).iterrows():
        print(f"\n{i+1}.")
        print(f"  Ground: {row['ground_truth']}")
        print(f"  Pred:   {row['prediction']}")
        print(f"  WER: {row['wer']:.1f}% | {'✓' if row['correct'] else '✗'}")

    print("\n✅ Evaluation complete!")
    print(f"📁 Results saved to: {output_csv}")
    print("=" * 70 + "\n")

    return results_df


# ============================================================================
# MODES
# ============================================================================

def quick_test(num_samples=10, use_cpu=False):
    """Quick test with small number of samples"""
    print("\n🧪 QUICK TEST MODE")
    output_csv = get_timestamped_output_path(HF_MODEL_NAME)
    return evaluate_hf_model(
        HF_MODEL_NAME,
        TEST_CSV,
        AUDIO_DIR,
        output_csv,
        max_samples=num_samples,
        use_cpu=use_cpu
    )


def full_evaluation(use_cpu=False):
    """Full evaluation on entire test set"""
    print("\n📊 FULL EVALUATION MODE")
    output_csv = get_timestamped_output_path(HF_MODEL_NAME)
    return evaluate_hf_model(
        HF_MODEL_NAME,
        TEST_CSV,
        AUDIO_DIR,
        output_csv,
        max_samples=MAX_SAMPLES,
        use_cpu=use_cpu
    )


def compare_with_local(local_model_path, num_samples=50):
    """Compare HF model with your local trained model"""
    print("\n🔬 COMPARISON MODE")
    print(f"HF Model: {HF_MODEL_NAME}")
    print(f"Local Model: {local_model_path}")
    
    # Test HF model
    print("\n" + "="*70)
    print("TESTING HUGGING FACE MODEL")
    print("="*70)
    hf_csv = get_timestamped_output_path(HF_MODEL_NAME, "results/comparison")
    hf_results = evaluate_hf_model(
        HF_MODEL_NAME,
        TEST_CSV,
        AUDIO_DIR,
        hf_csv,
        max_samples=num_samples,
        use_cpu=False
    )
    
    # Test local model
    print("\n" + "="*70)
    print("TESTING YOUR LOCAL MODEL")
    print("="*70)
    local_csv = get_timestamped_output_path("local_model", "results/comparison")
    local_results = evaluate_hf_model(
        local_model_path,
        TEST_CSV,
        AUDIO_DIR,
        local_csv,
        max_samples=num_samples,
        use_cpu=False
    )
    
    # Compare
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    if hf_results is not None and local_results is not None:
        hf_wer = hf_results[hf_results['wer'] < 100]['wer'].mean()
        local_wer = local_results[local_results['wer'] < 100]['wer'].mean()
        
        print(f"\nHugging Face Model WER: {hf_wer:.2f}%")
        print(f"Your Local Model WER: {local_wer:.2f}%")
        
        if hf_wer < local_wer:
            print(f"\n✓ HF model is better by {local_wer - hf_wer:.2f}%")
        else:
            print(f"\n✓ Your model is better by {hf_wer - local_wer:.2f}%")
    
    print("="*70 + "\n")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import sys

    print("\n" + "="*70)
    print("HUGGING FACE MODEL EVALUATOR")
    print("="*70)
    print(f"\nModel: {HF_MODEL_NAME}")
    print(f"Test Data: {TEST_CSV}")
    print("="*70 + "\n")

    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        
        if cmd == "quick":
            # Quick test
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            quick_test(n, use_cpu=False)
        
        elif cmd == "quick-cpu":
            # Quick test on CPU
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            quick_test(n, use_cpu=True)
        
        elif cmd == "full":
            # Full evaluation
            full_evaluation(use_cpu=False)
        
        elif cmd == "full-cpu":
            # Full evaluation on CPU
            full_evaluation(use_cpu=True)
        
        elif cmd == "compare":
            # Compare with local model
            if len(sys.argv) < 3:
                print("Usage: python evaluate_hf_model.py compare <local_model_path> [num_samples]")
                exit(1)
            local_path = sys.argv[2]
            n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
            compare_with_local(local_path, n)
        
        else:
            print("Unknown command!")
            print("\nUsage:")
            print("  python evaluate_hf_model.py quick [N]           # Quick test (GPU)")
            print("  python evaluate_hf_model.py quick-cpu [N]       # Quick test (CPU)")
            print("  python evaluate_hf_model.py full                # Full eval (GPU)")
            print("  python evaluate_hf_model.py full-cpu            # Full eval (CPU)")
            print("  python evaluate_hf_model.py compare <path> [N]  # Compare models")
    
    else:
        print("Options:")
        print("1. Quick test (10 samples) - GPU")
        print("2. Quick test (10 samples) - CPU")
        print("3. Full evaluation - GPU")
        print("4. Full evaluation - CPU")
        print("5. Compare with your model")
        
        choice = input("\nSelect (1-5): ").strip()
        
        if choice == "1":
            quick_test(use_cpu=False)
        elif choice == "2":
            quick_test(use_cpu=True)
        elif choice == "3":
            full_evaluation(use_cpu=False)
        elif choice == "4":
            full_evaluation(use_cpu=True)
        elif choice == "5":
            local = input("Enter your model path: ").strip()
            compare_with_local(local)
        else:
            print("Invalid choice")