"""
Memory-Efficient VAKYANSH (IndicWav2Vec2) Punjabi Fine-Tuning
- Built-in validation and WER monitoring
- Works on 4GB GPU without large gradient accumulation
"""

import torch
import pandas as pd
import numpy as np
import gc
from pathlib import Path
from datasets import Dataset, Audio
from transformers import (
    AutoProcessor,
    AutoModelForCTC,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
import evaluate
from dataclasses import dataclass
from typing import Union
import transformers
transformers.logging.set_verbosity_error()

TRAIN_CSV = "./dataset_splits/train/train_metadata_augmented.csv"
TEST_CSV  = "./dataset_splits/test/test_metadata.csv"
AUDIO_DIR_TRAIN = "./dataset_splits/train/audio"
AUDIO_DIR_TEST  = "./dataset_splits/test/audio"
OUTPUT_DIR = "./models/vakyansh_punjabi_finetuned"
MODEL_NAME = "Harveenchadha/vakyansh-wav2vec2-punjabi-pam-10"
BATCH_SIZE = 1 
LEARNING_RATE = 3e-5
NUM_EPOCHS = 10

# ===============================
# GPU MEMORY CLEANUP
# ===============================
def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}")
clear_gpu()

# ===============================
# CREATE HF DATASET
# ===============================
def create_dataset(csv_path, audio_dir):
    df = pd.read_csv(csv_path)
    df = df[df['filepath'].notnull()]  
    data = [
        {"audio": str(Path(audio_dir)/row["filepath"]),
         "text": row["RECORDED_TEXT"]}
        for _, row in df.iterrows()
        if (Path(audio_dir)/row["filepath"]).exists()
    ]
    dataset = Dataset.from_list(data)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return dataset

print("\n📂 Loading datasets...")
train_dataset = create_dataset(TRAIN_CSV, AUDIO_DIR_TRAIN)
test_dataset  = create_dataset(TEST_CSV, AUDIO_DIR_TEST)

# Split small validation set (~5-10%)
train_valid_split = train_dataset.train_test_split(test_size=0.05)
train_dataset = train_valid_split["train"]
valid_dataset = train_valid_split["test"]

print(f"Train samples: {len(train_dataset)}")
print(f"Validation samples: {len(valid_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# ===============================
# LOAD MODEL
# ===============================
print(f"\n📥 Loading model: {MODEL_NAME}")
processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForCTC.from_pretrained(MODEL_NAME)
model.gradient_checkpointing_enable()
model.to(device)

# ===============================
# PREPROCESSING
# ===============================
def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_values"] = processor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_values[0]
    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch

print("\n⚙️ Extracting waveform features...")
# ===============================
# PREPROCESS TEST SET ONCE
# ===============================
from datasets import load_from_disk
from pathlib import Path

PROCESSED_DIR = Path("./vakyansh_splits")
TRAIN_PROCESSED_PATH = PROCESSED_DIR / "train_dataset_processed"
VALID_PROCESSED_PATH = PROCESSED_DIR / "valid_dataset_processed"

# ===============================
# PREPROCESS TRAIN & VALID (5% split)
# ===============================
if TRAIN_PROCESSED_PATH.exists() and VALID_PROCESSED_PATH.exists():
    print("📂 Loading preprocessed train and valid datasets from disk...")
    train_dataset = load_from_disk(TRAIN_PROCESSED_PATH)
    valid_dataset = load_from_disk(VALID_PROCESSED_PATH)
else:
    print("⚙️ Preprocessing train dataset and creating 5% validation split...")
    full_dataset = create_dataset(TRAIN_CSV, AUDIO_DIR_TRAIN)
    
    # Split 5% for validation
    split = full_dataset.train_test_split(test_size=0.05, seed=42)
    train_dataset = split["train"].map(
        prepare_dataset, remove_columns=full_dataset.column_names, num_proc=2
    )
    valid_dataset = split["test"].map(
        prepare_dataset, remove_columns=full_dataset.column_names, num_proc=2
    )

    print("💾 Saving preprocessed train and valid datasets to disk...")
    PROCESSED_DIR.mkdir(exist_ok=True)
    train_dataset.save_to_disk(TRAIN_PROCESSED_PATH)
    valid_dataset.save_to_disk(VALID_PROCESSED_PATH)

# ===============================
# DATA COLLATOR
# ===============================
@dataclass
class DataCollatorCTCWithPadding:
    processor: AutoProcessor
    padding: Union[bool, str] = True

    def __call__(self, features):
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [f["labels"] for f in features]

        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )

        labels_batch = self.processor.tokenizer.pad(
            {"input_ids": label_features},
            padding=True,
            return_tensors="pt",
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["input_ids"] == processor.tokenizer.pad_token_id,
            -100,
        )
        batch["labels"] = labels
        return batch

data_collator = DataCollatorCTCWithPadding(processor)

# ===============================
# METRICS
# ===============================
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = np.argmax(pred.predictions, axis=-1)
    pred_str = processor.batch_decode(pred_ids)
    label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
    label_str = processor.batch_decode(label_ids)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer*100}

# ===============================
# TRAINING ARGUMENTS
# ===============================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=1,  
    learning_rate=LEARNING_RATE,
    num_train_epochs=NUM_EPOCHS,
    logging_steps=20,
    save_strategy="epoch",
    eval_strategy="epoch",
    fp16=torch.cuda.is_available(),
    save_total_limit=2,
    warmup_steps=200,
    report_to="tensorboard",

    load_best_model_at_end=True,
    metric_for_best_model="wer",      
    greater_is_better=False,          
)


# ===============================
# TRAINER
# ===============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    tokenizer=processor,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

# ===============================
# START TRAINING
# ===============================
print("\n🚀 Starting Vakyansh Training...\n")
trainer.train()

# ===============================
# SAVE MODEL
# ===============================
print("\n💾 Saving model...")
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print("\n✅ Training complete!")