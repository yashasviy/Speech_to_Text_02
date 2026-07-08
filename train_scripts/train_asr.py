"""
MEMORY-EFFICIENT Training Script
For systems with limited GPU memory (4-8GB)
"""

import torch
from transformers import (
    WhisperProcessor, 
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from datasets import Dataset, load_from_disk
import pandas as pd
from pathlib import Path
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import evaluate
import librosa
from tqdm import tqdm

# ============================================================================
# MEMORY-OPTIMIZED CONFIGURATION
# ============================================================================

TRAIN_CSV = "./dataset_splits/train/train_metadata_augmented.csv"
TEST_CSV = "./dataset_splits/test/test_metadata.csv"
AUDIO_DIR_TRAIN = "./dataset_splits/train/audio"
AUDIO_DIR_TEST = "./dataset_splits/test/audio"
OUTPUT_DIR= "./drishti_punjabi_asr_model"
# OUTPUT_DIR = "./whisper_punjabi_model"
CACHE_DIR = "./processed_datasets"

# MODEL_NAME = "openai/whisper-small"
MODEL_NAME = "DrishtiSharma/whisper-large-v2-punjabi-700-steps"
LANGUAGE = "punjabi"
TASK = "transcribe"

# MEMORY-EFFICIENT SETTINGS
BATCH_SIZE = 1                  # Very small batch size
GRADIENT_ACCUMULATION_STEPS = 8  # Simulate larger batch (effective batch = 1 * 8 = 8)
LEARNING_RATE = 1e-5
NUM_EPOCHS = 10
EVAL_STEPS = 100
SAVE_STEPS = 500

# For testing
MAX_TRAIN_SAMPLES = None  # Set to 500 for quick test
MAX_TEST_SAMPLES = None   # Set to 50 for quick test


def clear_gpu_memory():
    """Clear GPU cache"""
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def process_and_cache_dataset(csv_path, audio_dir, cache_path, processor, max_samples=None):
    """Process and cache dataset"""
    cache_path = Path(cache_path)
    
    if cache_path.exists():
        print(f"\n✓ Loading from cache: {cache_path}")
        dataset = load_from_disk(str(cache_path))
        print(f"✓ Loaded {len(dataset)} samples")
        return dataset
    
    print(f"\n⚙️  Processing dataset...")
    print(f"   CSV: {csv_path}")
    
    df = pd.read_csv(csv_path)
    if max_samples:
        df = df.head(max_samples)
        print(f"   Limited to {max_samples} samples")
    
    print(f"   Total: {len(df)}")
    
    processed_data = []
    audio_dir = Path(audio_dir)
    
    print("\n   Processing audio...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="   Progress"):
        audio_path = audio_dir / row['filepath']
        
        if not audio_path.exists():
            continue
        
        try:
            audio_array, _ = librosa.load(str(audio_path), sr=16000)
            
            input_features = processor(
                audio_array,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features[0]
            
            labels = processor.tokenizer(row['RECORDED_TEXT']).input_ids
            
            processed_data.append({
                'input_features': input_features.numpy(),
                'labels': labels
            })
            
        except Exception as e:
            continue
    
    print(f"\n   ✓ Processed {len(processed_data)} files")
    
    dataset = Dataset.from_dict({
        'input_features': [d['input_features'] for d in processed_data],
        'labels': [d['labels'] for d in processed_data]
    })
    
    print(f"\n   💾 Saving cache: {cache_path}")
    dataset.save_to_disk(str(cache_path))
    print(f"   ✓ Cached!")
    
    return dataset


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Memory-efficient data collator"""
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [torch.tensor(feature["input_features"]) for feature in features]
        
        labels = []
        for feature in features:
            label = feature["labels"]
            if isinstance(label, torch.Tensor):
                label = label.tolist()
            labels.append(label)
        
        batch = {"input_features": torch.stack(input_features)}
        
        max_label_length = max(len(l) for l in labels)
        padded_labels = []
        
        for label in labels:
            padding_length = max_label_length - len(label)
            padded_label = label + [-100] * padding_length
            padded_labels.append(padded_label)
        
        batch["labels"] = torch.tensor(padded_labels)
        
        return batch


def compute_metrics(pred, processor, metric):
    """Compute WER"""
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    
    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


def train_model():
    """Memory-efficient training"""
    
    print("\n" + "="*70)
    print("MEMORY-EFFICIENT PUNJABI ASR TRAINING")
    print("="*70)
    
    # Clear GPU memory before starting
    clear_gpu_memory()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🖥️  Device: {device}")
    
    if torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(0)
        gpu_memory = gpu_props.total_memory / (1024**3)  # GB
        print(f"   GPU: {gpu_props.name}")
        print(f"   Memory: {gpu_memory:.2f} GB")
    
    # Load model
    print(f"\n📥 Loading model: {MODEL_NAME}")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=LANGUAGE, task=TASK
    )
    
    # Enable gradient checkpointing to save memory
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    
    print("✓ Model loaded with gradient checkpointing")
    
    # Clear memory after model loading
    clear_gpu_memory()
    
    cache_dir = Path(CACHE_DIR)
    cache_dir.mkdir(exist_ok=True)
    
    print("\n" + "="*70)
    print("LOADING DATA")
    print("="*70)
    
    train_dataset = process_and_cache_dataset(
        TRAIN_CSV,
        AUDIO_DIR_TRAIN,
        cache_dir / "train_cache",
        processor,
        max_samples=MAX_TRAIN_SAMPLES
    )
    
    test_dataset = process_and_cache_dataset(
        TEST_CSV,
        AUDIO_DIR_TEST,
        cache_dir / "test_cache",
        processor,
        max_samples=MAX_TEST_SAMPLES
    )
    
    print("\n✅ Data ready!")
    
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    metric = evaluate.load("wer")
    
    # Memory-efficient training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=100,
        num_train_epochs=NUM_EPOCHS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
        predict_with_generate=True,
        generation_max_length=225,
        fp16=torch.cuda.is_available(),
        report_to=["tensorboard"],
        save_total_limit=1,  # Keep only 1 checkpoint to save disk space
        dataloader_num_workers=0,
        dataloader_pin_memory=False,  # Disable pin memory to save GPU memory
        gradient_checkpointing=True,
        optim="adamw_torch",  # Use PyTorch AdamW (slightly more memory efficient)
    )
    
    print("\n📋 Memory-Efficient Configuration:")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"   Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"   Gradient checkpointing: Enabled")
    print(f"   Mixed precision (FP16): {torch.cuda.is_available()}")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Test samples: {len(test_dataset)}")
    
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=lambda pred: compute_metrics(pred, processor, metric),
    )
    
    print("\n" + "="*70)
    print("🚀 STARTING TRAINING")
    print("="*70)
    print("\n💡 Training with batch_size=1 and gradient_accumulation=8")
    print("   This uses less memory but takes same time as batch_size=8\n")
    
    try:
        trainer.train()
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n❌ Still out of memory!")
            print("\n💡 Try these options:")
            print("   1. Use smaller model: whisper-tiny or whisper-base")
            print("   2. Reduce MAX_TRAIN_SAMPLES to 500 for testing")
            print("   3. Train on CPU (very slow): set device to 'cpu'")
            print("   4. Use Google Colab with better GPU")
            raise
    
    print("\n💾 Saving model...")
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    
    print(f"\n✅ Training complete! Model: {OUTPUT_DIR}")
    
    print("\n📊 Final evaluation...")
    metrics = trainer.evaluate()
    
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"Word Error Rate (WER): {metrics['eval_wer']:.2f}%")
    print("="*70 + "\n")
    
    clear_gpu_memory()
    
    return trainer, model, processor


def transcribe_audio(audio_path, model_dir=OUTPUT_DIR):
    """Transcribe audio"""
    print(f"\n🎤 Transcribing: {audio_path}")
    
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir)
    
    audio, sr = librosa.load(audio_path, sr=16000)
    input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    input_features = input_features.to(device)
    
    with torch.no_grad():
        predicted_ids = model.generate(input_features)
    
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    print(f"📝 Transcription: {transcription}")
    
    return transcription


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "transcribe":
        if len(sys.argv) < 3:
            print("Usage: python train_low_memory.py transcribe <audio_file>")
            sys.exit(1)
        transcribe_audio(sys.argv[2])
    
    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        print("\n🧪 TEST MODE - 500 train + 50 test samples")
        MAX_TRAIN_SAMPLES = 500
        MAX_TEST_SAMPLES = 50
        train_model()
    
    elif len(sys.argv) > 1 and sys.argv[1] == "tiny":
        print("\n🔬 TINY MODEL MODE - Using whisper-tiny")
        MODEL_NAME = "openai/whisper-tiny"
        MAX_TRAIN_SAMPLES = 500
        MAX_TEST_SAMPLES = 50
        train_model()
    
    elif len(sys.argv) > 1 and sys.argv[1] == "clear-cache":
        import shutil
        cache_dir = Path(CACHE_DIR)
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            print(f"✓ Cleared cache: {cache_dir}")
    
    else:
        print("\n" + "="*70)
        print("MEMORY-EFFICIENT TRAINING")
        print("="*70)
        print("\nFor GPUs with 4-8GB memory")
        print("\nOptions:")
        print("  python train_low_memory.py              # Full training")
        print("  python train_low_memory.py test         # Quick test (500 samples)")
        print("  python train_low_memory.py tiny         # Smallest model (whisper-tiny)")
        print("  python train_low_memory.py transcribe   # Transcribe audio")
        print("  python train_low_memory.py clear-cache  # Clear cache")
        print()
        
        response = input("Start training? (y/n): ")
        if response.lower() == 'y':
            train_model()
        else:
            print("\n💡 Try 'test' mode first to verify it works:")
            print("   python train_low_memory.py test")