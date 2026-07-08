
from audio_augmentation import split_dataset_for_asr

CSV_PATH = "/home/dr-sahambi/WhisperH/dataset/all_data.csv"        
AUDIO_DIR = "/home/dr-sahambi/WhisperH"                   


OUTPUT_DIR = "./dataset_splits"         # Where to save the output
TEST_SIZE = 0.2                         # 20% for testing
VAL_SIZE = 0.1                          # 10% for validation
STRATIFY_BY = 'DIALECT'                 # Balance by dialect
AUGMENT = True                          # Create augmented training data
NUM_AUGMENTATIONS = 5                   # How many augmented versions per file

# ============================================================================
# RUN THE SCRIPT 
# ============================================================================

if __name__ == "__main__":
    print("\n" + "🎵" * 35)
    print("SIMPLE DATASET SPLITTER")
    print("🎵" * 35 + "\n")
    
    print("Configuration:")
    print(f"  CSV: {CSV_PATH}")
    print(f"  Audio: {AUDIO_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Splits: {(1-TEST_SIZE-VAL_SIZE)*100:.0f}% train, {VAL_SIZE*100:.0f}% val, {TEST_SIZE*100:.0f}% test")
    print(f"  Augment: {AUGMENT} ({NUM_AUGMENTATIONS} per file)" if AUGMENT else "  Augment: No")
    print()
    
    input("Press Enter to start (or Ctrl+C to cancel)...")
    
    try:
        paths = split_dataset_for_asr(
            csv_path=CSV_PATH,
            audio_base_dir=AUDIO_DIR,
            output_dir=OUTPUT_DIR,
            test_size=TEST_SIZE,
            stratify_by=STRATIFY_BY,
            augment_train=AUGMENT,
            augmentations_per_file=NUM_AUGMENTATIONS
        )
        
        print("\n✅ DONE!")
        print(f"\nYour splits are in: {OUTPUT_DIR}/")
        print(f"  - Train: {paths['train_csv']}")
        print(f"  - Test: {paths['test_csv']}")
        
    except FileNotFoundError:
        print("\n❌ Error: Could not find CSV or audio files")
        print("Please check:")
        print(f"  1. CSV exists at: {CSV_PATH}")
        print(f"  2. Audio folder exists at: {AUDIO_DIR}")
        print(f"  3. Filepaths in CSV are relative to: {AUDIO_DIR}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure your CSV has these columns:")
        print("     filepath,DIALECT,MOTHER_TONGUE,READ_SCRIPT,RECORDED_TEXT,")
        print("     TRANSLITERATION,GENDER,AGE_GROUP,DISTRICT")
        print("  2. Make sure audio files exist where CSV says they are")