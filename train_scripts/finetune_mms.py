"""
Fine-tune Facebook MMS-1b for Punjabi ASR.
Uses adapter-based fine-tuning (memory efficient).
"""

import os

# Default to single GPU to avoid NCCL/DataParallel crashes on multi-GPU systems.
# To use multi-GPU manually, run with MMS_MULTI_GPU=1.
if os.environ.get("MMS_MULTI_GPU", "0") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
import pandas as pd
from transformers import (
    Wav2Vec2ForCTC,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset, load_from_disk
import librosa
import numpy as np
from pathlib import Path
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union

# ===================== CONFIG =====================
TRAIN_CSV = "./dataset_splits/train/train_metadata.csv"
TEST_CSV = "./dataset_splits/test/test_metadata.csv"
AUDIO_DIR_TRAIN = "./dataset_splits/train/audio"
AUDIO_DIR_TEST = "./dataset_splits/test/audio"

MODEL_ID = "facebook/mms-1b-all"
TARGET_LANG = "pan"  # Punjabi
OUTPUT_DIR = "./mms_punjabi_finetuned"
CACHE_DIR = "./processed_datasets_mms"

# Training settings
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 5
EVAL_STEPS = 100
SAVE_STEPS = 500

# For testing
MAX_TRAIN_SAMPLES = None  # Set to 500 for quick test
MAX_TEST_SAMPLES = None


def prepare_dataset(csv_path, audio_dir, processor, cache_path=None, max_samples=None):
    """Load and prepare dataset for CTC training"""
    cache_path = Path(cache_path) if cache_path else None
    
    if cache_path and cache_path.exists():
        print(f"Loading cached dataset from: {cache_path}")
        return load_from_disk(str(cache_path))
    
    print(f"Preparing dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    if max_samples:
        df = df.head(max_samples)
        print(f"Limited to {max_samples} samples")
    
    audio_dir = Path(audio_dir)
    processed_data = []
    
    print("Processing audio files...")
    for idx, row in df.iterrows():
        audio_path = audio_dir / row["filepath"]
        text = row["RECORDED_TEXT"]
        
        if not audio_path.exists():
            print(f"  ⚠ Missing: {audio_path}")
            continue
        
        try:
            # Load audio
            audio, sr = librosa.load(str(audio_path), sr=16000)
            
            # Ensure audio is not empty
            if len(audio) < 16000 * 0.5:  # Less than 0.5 seconds
                print(f"  ⚠ Audio too short: {audio_path}")
                continue
            
            # Process audio with processor
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            input_values = inputs.input_values[0].numpy()
            
            # Tokenize text
            labels = processor.tokenizer(text).input_ids
            
            processed_data.append({
                "input_values": input_values,
                "labels": labels,
                "filename": row["filepath"],
                "text": text,
            })
            
            if (idx + 1) % 500 == 0:
                print(f"  Processed {idx + 1}/{len(df)} files")
        
        except Exception as e:
            print(f"  ❌ Error processing {audio_path}: {str(e)}")
            continue
    
    print(f"✓ Processed {len(processed_data)} samples")
    
    dataset = Dataset.from_dict({
        "input_values": [d["input_values"] for d in processed_data],
        "labels": [d["labels"] for d in processed_data],
        "filename": [d["filename"] for d in processed_data],
        "text": [d["text"] for d in processed_data],
    })

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving dataset to: {cache_path}")
        dataset.save_to_disk(str(cache_path))
    
    return dataset


@dataclass
class DataCollatorCTCWithPaddingCustom:
    """Data collator for CTC with variable-length inputs/labels"""
    processor: Any
    padding: Union[bool, str] = "longest"

    def __call__(self, features: List[Dict[str, Union[List[int], np.ndarray]]]) -> Dict[str, torch.Tensor]:
        # Separate input_values and labels
        input_features = [torch.tensor(feature["input_values"]) for feature in features]
        label_features = [feature["labels"] for feature in features]
        
        # Pad input_values
        input_values = torch.nn.utils.rnn.pad_sequence(
            input_features, batch_first=True
        )
        
        # Pad labels
        max_label_len = max(len(labels) for labels in label_features)
        padded_labels = []
        for labels in label_features:
            padding_len = max_label_len - len(labels)
            padded = labels + [-100] * padding_len  # -100 is ignore index
            padded_labels.append(padded)
        
        labels = torch.tensor(padded_labels)
        
        # Create attention mask for input_values
        attention_mask = torch.ones(input_values.shape, dtype=torch.long)
        for i, feature in enumerate(features):
            seq_len = len(feature["input_values"])
            attention_mask[i, seq_len:] = 0
        
        batch = {
            "input_values": input_values,
            "labels": labels,
            "attention_mask": attention_mask,
        }
        
        return batch


def compute_metrics(pred, processor, metric):
    """Compute WER metric"""
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    if isinstance(pred_ids, tuple):
        pred_ids = pred_ids[0]
    if isinstance(pred_ids, np.ndarray) and pred_ids.ndim == 3:
        pred_ids = np.argmax(pred_ids, axis=-1)
    
    # Replace -100 (ignore index) with pad token
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    
    # Decode predictions and references
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    
    # Compute WER
    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


def finetune_mms():
    """Fine-tune MMS-1b for Punjabi"""
    print("\n" + "=" * 70)
    print("MMS-1B PUNJABI FINE-TUNING")
    print("=" * 70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    
    if torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu_props.name} ({gpu_props.total_memory / 1024**3:.2f} GB)")
    
    # Load model and processor
    print(f"\nLoading {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    
    # Set target language and load adapter
    processor.tokenizer.set_target_lang(TARGET_LANG)
    model.load_adapter(TARGET_LANG)
    
    print("✓ Model and adapter loaded")
    
    # Prepare datasets
    print("\n" + "=" * 70)
    print("PREPARING DATA")
    print("=" * 70)
    
    train_dataset = prepare_dataset(
        TRAIN_CSV,
        AUDIO_DIR_TRAIN,
        processor,
        cache_path=Path(CACHE_DIR) / "train_cache",
        max_samples=MAX_TRAIN_SAMPLES,
    )
    
    test_dataset = prepare_dataset(
        TEST_CSV,
        AUDIO_DIR_TEST,
        processor,
        cache_path=Path(CACHE_DIR) / "test_cache",
        max_samples=MAX_TEST_SAMPLES,
    )
    
    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Data collator and metric
    data_collator = DataCollatorCTCWithPaddingCustom(processor=processor)
    metric = evaluate.load("wer")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=2,
        learning_rate=LEARNING_RATE,
        warmup_steps=500,
        num_train_epochs=NUM_EPOCHS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
        report_to=["tensorboard"],
        dataloader_num_workers=4,
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
    )
    
    print("\n" + "=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Mixed precision: {torch.cuda.is_available()}")
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=lambda pred: compute_metrics(pred, processor, metric),
    )
    
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    
    try:
        train_result = trainer.train()
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"\n❌ Out of memory!")
            print("Try reducing BATCH_SIZE or using a smaller model")
            raise
        print(f"\n❌ Training runtime error: {e}")
        raise

    print(f"\nTrain global steps: {trainer.state.global_step}")
    print(f"Train metrics: {train_result.metrics}")

    if trainer.state.global_step == 0:
        raise RuntimeError(
            "Training finished with 0 optimization steps. Check dataset, training args, and logs."
        )

    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    
    # Save model
    print("\nSaving model...")
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"✓ Model saved to: {OUTPUT_DIR}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"\n✓ Fine-tuned MMS model saved to: {OUTPUT_DIR}")
    print(f"✓ To evaluate, run: python evaluate_mms.py")
    print("   (Update MODEL_ID in evaluate_mms.py to use your fine-tuned model)")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        print("TEST MODE - Using 500 train + 50 test samples")
        MAX_TRAIN_SAMPLES = 500
        MAX_TEST_SAMPLES = 50
    
    finetune_mms()
