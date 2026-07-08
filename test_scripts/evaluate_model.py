"""
Evaluation Script - For FP16-Trained Models
Properly loads models that were trained with mixed precision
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

MAX_SAMPLES = None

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
# EVALUATION WITH PROPER FP16 HANDLING
# ============================================================================

def evaluate_and_save_predictions(
    model_dir,
    test_csv,
    audio_dir,
    output_csv,
    max_samples=None
):
    print("\n" + "=" * 70)
    print("EVALUATION - FP16-TRAINED MODEL HANDLER")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        print("\n⚠️  No GPU available")

    # Load processor first
    print(f"\n📥 Loading processor from: {model_dir}")
    processor = WhisperProcessor.from_pretrained(model_dir)
    
    # Load model with special handling for FP16-trained models
    print(f"📥 Loading model from: {model_dir}")
    
    try:
        # Try loading with torch_dtype=torch.float32 to force FP32
        model = WhisperForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=torch.float32,  # Force FP32 loading
            low_cpu_mem_usage=True
        )
        print("✓ Model loaded with torch_dtype=float32")
    except:
        # Fallback: load normally then convert
        model = WhisperForConditionalGeneration.from_pretrained(model_dir)
        print("✓ Model loaded (fallback method)")
    
    # Move to device
    model = model.to(device)
    
    # Ensure everything is float32
    model = model.float()
    
    # Remove deprecated forced_decoder_ids that cause warnings
    model.generation_config.forced_decoder_ids = None
    
    model.eval()
    
    print(f"✓ Model ready on {device} (FP32)")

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

            if audio is None or len(audio) < 1600:
                raise ValueError("Audio too short")

            # Process audio (ensure FP32)
            with torch.no_grad():
                inputs = processor(
                    audio,
                    sampling_rate=16000,
                    return_tensors="pt"
                )
                
                input_features = inputs.input_features.to(device)
                
                # Generate with simplified parameters (no task/language)
                predicted_ids = model.generate(
                    input_features,
                    max_length=448,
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
            print(f"\n❌ Error on {row['filepath']}: {type(e).__name__}: {str(e)}")
            results.append({
                "filename": row["filepath"],
                "ground_truth": ground_truth,
                "prediction": f"ERROR: {str(e)}",
                "wer": 100.0,
                "correct": False,
            })
        
        # Clear cache periodically
        if device == "cuda" and (idx + 1) % 5 == 0:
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
    correct = results_df["correct"].sum()
    accuracy = 100 * correct / total if total else 0
    avg_wer = results_df["wer"].mean()

    print(f"\nTotal samples: {total}")
    print(f"Exact matches: {correct} ({accuracy:.2f}%)")
    print(f"Average WER: {avg_wer:.2f}%")

    # Show examples
    print(f"\n📝 Sample Predictions:")
    for i, row in results_df.head(3).iterrows():
        if row['prediction'] != 'ERROR':
            print(f"\n{i+1}.")
            print(f"  Ground: {row['ground_truth']}")
            print(f"  Pred:   {row['prediction']}")
            print(f"  WER: {row['wer']:.1f}% | {'✓' if row['correct'] else '✗'}")

    print("\n✅ Evaluation complete!")
    print("=" * 70 + "\n")

    return results_df


# ============================================================================
# MODES
# ============================================================================

def quick_evaluation(num_samples=10):
    print("\n🧪 QUICK EVALUATION")
    output_csv = get_timestamped_output_path(MODEL_DIR, "results/quick")
    return evaluate_and_save_predictions(
        MODEL_DIR,
        TEST_CSV,
        AUDIO_DIR,
        output_csv,
        max_samples=num_samples
    )


def full_evaluation():
    print("\n📊 FULL EVALUATION")
    output_csv = get_timestamped_output_path(MODEL_DIR, "results")
    return evaluate_and_save_predictions(
        MODEL_DIR,
        TEST_CSV,
        AUDIO_DIR,
        output_csv,
        max_samples=MAX_SAMPLES
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "quick":
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            quick_evaluation(n)
        elif sys.argv[1] == "full":
            full_evaluation()
        else:
            print("Usage:")
            print("  python evaluate_model_proper.py quick [num]")
            print("  python evaluate_model_proper.py full")
    else:
        print("\n" + "="*70)
        print("MODEL EVALUATION - FP16-TRAINED MODEL HANDLER")
        print("="*70)
        print("\n1. Quick test (10 samples)")
        print("2. Full evaluation")
        choice = input("\nSelect (1/2): ").strip()
        
        if choice == "1":
            quick_evaluation()
        elif choice == "2":
            full_evaluation()
        else:
            print("Invalid")

# """
# Evaluation Script - Generate CSV with Predictions vs Ground Truth
# """

# import torch
# from transformers import WhisperProcessor, WhisperForConditionalGeneration
# import pandas as pd
# from pathlib import Path
# import librosa
# from tqdm import tqdm
# from jiwer import wer
# import csv
# from datetime import datetime
# import os


# # ============================================================================
# # CONFIGURATION
# # ============================================================================

# MODEL_DIR = "./drishti_punjabi_asr_model"  # Your trained model
# TEST_CSV = "./dataset_splits/test/test_metadata.csv"
# AUDIO_DIR = "./dataset_splits/test/audio"
# OUTPUT_CSV = "./evaluation_results.csv"

# # Set to smaller number for quick test
# MAX_SAMPLES = None  # Set to 50 for quick test

# def get_timestamped_output_path(model_dir, results_dir="results"):
#     """
#     Create results/<model_name>_evaluation_<date>_<time>.csv
#     """
#     os.makedirs(results_dir, exist_ok=True)

#     model_name = Path(model_dir).name
#     timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

#     filename = f"{model_name}_evaluation_{timestamp}.csv"
#     return str(Path(results_dir) / filename)

# def evaluate_and_save_predictions(model_dir, test_csv, audio_dir, output_csv, max_samples=None):
#     """
#     Evaluate model and save predictions to CSV
    
#     Output CSV columns:
#     - filename
#     - ground_truth
#     - prediction
#     - wer (word error rate for this sample)
#     - correct (whether prediction matches exactly)
#     """
    
#     print("\n" + "="*70)
#     print("EVALUATION - PREDICTIONS VS GROUND TRUTH")
#     print("="*70)
    
#     # Load model and processor
#     print(f"\n📥 Loading model from: {model_dir}")
#     processor = WhisperProcessor.from_pretrained(model_dir)
#     model = WhisperForConditionalGeneration.from_pretrained(model_dir)
    
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model.to(device)
#     model.eval()
    
#     print(f"✓ Model loaded on {device}")
    
#     # Load test data
#     print(f"\n📂 Loading test data from: {test_csv}")
#     df = pd.read_csv(test_csv)
    
#     if max_samples:
#         df = df.head(max_samples)
#         print(f"⚠ Limited to {max_samples} samples for testing")
    
#     print(f"✓ Loaded {len(df)} test samples")
    
#     # Prepare results
#     results = []
#     audio_dir = Path(audio_dir)
    
#     print(f"\n🎤 Generating predictions...")
    
#     for idx, row in tqdm(df.iterrows(), total=len(df), desc="Progress"):
#         audio_path = audio_dir / row['filepath']
#         ground_truth = row['RECORDED_TEXT']
        
#         if not audio_path.exists():
#             print(f"\n⚠ Missing: {audio_path}")
#             continue
        
#         try:
#             # Load audio
#             audio, sr = librosa.load(str(audio_path), sr=16000)
            
#             # Generate prediction
#             input_features = processor(
#                 audio,
#                 sampling_rate=16000,
#                 return_tensors="pt"
#             ).input_features.to(device)
            
#             with torch.no_grad():
#                 predicted_ids = model.generate(input_features)
            
#             prediction = processor.batch_decode(
#                 predicted_ids,
#                 skip_special_tokens=True
#             )[0]
            
#             # Calculate WER for this sample
#             sample_wer = wer(ground_truth, prediction) * 100
            
#             # Check if exact match
#             is_correct = (prediction.strip() == ground_truth.strip())
            
#             # Store result
#             results.append({
#                 'filename': row['filepath'],
#                 'ground_truth': ground_truth,
#                 'prediction': prediction,
#                 'wer': round(sample_wer, 2),
#                 'correct': is_correct,
#             })
            
#         except Exception as e:
#             print(f"\n❌ Error processing {audio_path}: {e}")
#             results.append({
#                 'filename': row['filepath'],
#                 'ground_truth': ground_truth,
#                 'prediction': f"ERROR: {str(e)}",
#                 'wer': 100.0,
#                 'correct': False,
#             })
    
#     # Save to CSV
#     print(f"\n💾 Saving results to: {output_csv}")
#     results_df = pd.DataFrame(results)
#     results_df.to_csv(output_csv, index=False, encoding='utf-8')
    
#     # Calculate overall statistics
#     print("\n" + "="*70)
#     print("EVALUATION RESULTS")
#     print("="*70)
    
#     total_samples = len(results_df)
#     correct_samples = results_df['correct'].sum()
#     accuracy = (correct_samples / total_samples * 100) if total_samples > 0 else 0
#     avg_wer = results_df['wer'].mean()
    
#     print(f"\n📊 Overall Statistics:")
#     print(f"   Total samples: {total_samples}")
#     print(f"   Exact matches: {correct_samples} ({accuracy:.2f}%)")
#     print(f"   Average WER: {avg_wer:.2f}%")
    
#     # Per-dialect statistics
#     if 'dialect' in results_df.columns and not results_df['dialect'].isna().all():
#         print(f"\n📊 Per-Dialect WER:")
#         dialect_wer = results_df.groupby('dialect')['wer'].mean()
#         for dialect, wer_val in dialect_wer.items():
#             print(f"   {dialect}: {wer_val:.2f}%")
    
#     # Show some examples
#     print(f"\n📝 Sample Predictions (first 5):")
#     print("="*70)
#     for idx, row in results_df.head(5).iterrows():
#         print(f"\nFile: {row['filename']}")
#         print(f"Ground Truth: {row['ground_truth']}")
#         print(f"Prediction:   {row['prediction']}")
#         print(f"WER: {row['wer']:.2f}% | Correct: {row['correct']}")
    
#     # Show worst predictions
#     print(f"\n❌ Worst Predictions (highest WER):")
#     print("="*70)
#     worst_5 = results_df.nlargest(5, 'wer')
#     for idx, row in worst_5.iterrows():
#         print(f"\nFile: {row['filename']}")
#         print(f"Ground Truth: {row['ground_truth']}")
#         print(f"Prediction:   {row['prediction']}")
#         print(f"WER: {row['wer']:.2f}%")
    
#     print("\n" + "="*70)
#     print(f"✅ Results saved to: {output_csv}")
#     print("="*70 + "\n")
    
#     return results_df


# def quick_evaluation(num_samples=10):
#     """Quick evaluation with just a few samples"""
#     print("\n🧪 QUICK EVALUATION MODE")

#     output_csv = get_timestamped_output_path(
#         MODEL_DIR,
#         results_dir="results/quick"
#     )

#     return evaluate_and_save_predictions(
#         MODEL_DIR,
#         TEST_CSV,
#         AUDIO_DIR,
#         output_csv,
#         max_samples=num_samples
#     )


# def full_evaluation():
#     """Full evaluation on entire test set"""
#     print("\n📊 FULL EVALUATION MODE")

#     output_csv = get_timestamped_output_path(MODEL_DIR)

#     return evaluate_and_save_predictions(
#         MODEL_DIR,
#         TEST_CSV,
#         AUDIO_DIR,
#         output_csv,
#         max_samples=MAX_SAMPLES
#     )



# if __name__ == "__main__":
#     import sys
    
#     if len(sys.argv) > 1:
#         if sys.argv[1] == "quick":
#             # Quick test with 10 samples
#             num = int(sys.argv[2]) if len(sys.argv) > 2 else 10
#             quick_evaluation(num)
        
#         elif sys.argv[1] == "full":
#             # Full evaluation
#             full_evaluation()
        
#         else:
#             print("Unknown command")
#             print("Usage:")
#             print("  python evaluate_model.py quick [num_samples]  # Quick test")
#             print("  python evaluate_model.py full                 # Full evaluation")
    
#     else:
#         print("\n" + "="*70)
#         print("MODEL EVALUATION TOOL")
#         print("="*70)
#         print("\nThis will generate a CSV with predictions vs ground truth")
#         print("\nOptions:")
#         print("  1. Quick test (10 samples)")
#         print("  2. Full evaluation (all test samples)")
#         print()
        
#         choice = input("Select option (1/2): ").strip()
        
#         if choice == "1":
#             quick_evaluation()
#         elif choice == "2":
#             full_evaluation()
#         else:
#             print("Invalid choice")