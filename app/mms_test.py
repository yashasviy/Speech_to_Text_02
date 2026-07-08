# ============================================
# MMS Punjabi Fine-Tuned Model Inference
# WITH DETAILED DEBUG LOGS
# ============================================

import os
import torch
import librosa
import numpy as np

from transformers import (
    Wav2Vec2ForCTC,
    AutoProcessor
)

# ------------------------------------------------
# MODEL + AUDIO PATHS
# ------------------------------------------------

MODEL_PATH = r"C:\Users\91798\Downloads\Speech_to_Text_02-main\mms_punjabi_finetuned"

AUDIO_PATH = r"C:\Users\91798\Downloads\Speech_to_Text_02-main\html\LDC-IL_Scheduled_Punjabi_Female_16To20_Sentence-S_SP-0001_S-0009.wav"

# ------------------------------------------------
# CHECK PATHS
# ------------------------------------------------

print("\n===================================")
print("CHECKING PATHS")
print("===================================")

print(f"\nModel path exists: {os.path.exists(MODEL_PATH)}")
print(f"Audio path exists: {os.path.exists(AUDIO_PATH)}")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"\nMODEL PATH NOT FOUND:\n{MODEL_PATH}")

if not os.path.exists(AUDIO_PATH):
    raise FileNotFoundError(f"\nAUDIO FILE NOT FOUND:\n{AUDIO_PATH}")

# ------------------------------------------------
# DEVICE
# ------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\n===================================")
print("DEVICE INFO")
print("===================================")

print(f"Using device: {device}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ------------------------------------------------
# LOAD PROCESSOR
# ------------------------------------------------

print("\n===================================")
print("LOADING PROCESSOR")
print("===================================")

try:
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("Processor loaded successfully!")

except Exception as e:
    print("\nERROR LOADING PROCESSOR")
    print(e)
    raise e

# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------

print("\n===================================")
print("LOADING MODEL")
print("===================================")

try:
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_PATH)

    print("Model loaded from checkpoint!")

    print(f"Model type: {type(model)}")

    total_params = sum(p.numel() for p in model.parameters())

    print(f"Total parameters: {total_params:,}")

except Exception as e:
    print("\nERROR LOADING MODEL")
    print(e)
    raise e

# ------------------------------------------------
# MOVE MODEL TO DEVICE
# ------------------------------------------------

print("\nMoving model to device...")

model.to(device)

model.eval()

print("Model moved successfully!")

# ------------------------------------------------
# LOAD AUDIO
# ------------------------------------------------

print("\n===================================")
print("LOADING AUDIO")
print("===================================")

TARGET_SR = 16000

try:

    speech, sr = librosa.load(
        AUDIO_PATH,
        sr=TARGET_SR,
        mono=True
    )

    speech = np.array(speech)

    print(f"Original SR: {sr}")
    print(f"Target SR: {TARGET_SR}")

    print(f"Audio shape: {speech.shape}")

    print(f"Audio dtype: {speech.dtype}")

    print(f"Min value: {speech.min()}")
    print(f"Max value: {speech.max()}")

    print(f"Audio length: {len(speech)/TARGET_SR:.2f} seconds")

except Exception as e:
    print("\nERROR LOADING AUDIO")
    print(e)
    raise e

# ------------------------------------------------
# CHECK EMPTY AUDIO
# ------------------------------------------------

print("\n===================================")
print("VALIDATING AUDIO")
print("===================================")

if len(speech) == 0:
    raise ValueError("Audio is empty!")

if np.isnan(speech).any():
    raise ValueError("Audio contains NaN values!")

if np.max(np.abs(speech)) == 0:
    raise ValueError("Audio is completely silent!")

print("Audio validation passed!")

# ------------------------------------------------
# PREPROCESS AUDIO
# ------------------------------------------------

print("\n===================================")
print("PREPROCESSING")
print("===================================")

try:

    inputs = processor(
        speech,
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True
    )

    print("Processor output keys:")
    print(inputs.keys())

    input_values = inputs.input_values.to(device)

    print(f"\nInput tensor shape: {input_values.shape}")

    print(f"Input dtype: {input_values.dtype}")

    print(f"Input device: {input_values.device}")

except Exception as e:
    print("\nERROR DURING PREPROCESSING")
    print(e)
    raise e

# ------------------------------------------------
# INFERENCE
# ------------------------------------------------

print("\n===================================")
print("RUNNING INFERENCE")
print("===================================")

try:

    with torch.no_grad():

        outputs = model(input_values)

        print("Forward pass completed!")

        logits = outputs.logits

        print(f"Logits shape: {logits.shape}")

        print(f"Logits dtype: {logits.dtype}")

        print(f"Logits min: {logits.min().item()}")

        print(f"Logits max: {logits.max().item()}")

    predicted_ids = torch.argmax(logits, dim=-1)

    print(f"\nPredicted IDs shape: {predicted_ids.shape}")

    print("Prediction completed!")

except Exception as e:
    print("\nERROR DURING INFERENCE")
    print(e)
    raise e

# ------------------------------------------------
# DECODE PREDICTION
# ------------------------------------------------

print("\n===================================")
print("DECODING")
print("===================================")

try:

    print("Predicted token IDs (first 50):")

    print(predicted_ids[0][:50])

    transcription = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0]

    print("\nDecoded successfully!")

except Exception as e:
    print("\nERROR DURING DECODING")
    print(e)
    raise e

# ------------------------------------------------
# FINAL OUTPUT
# ------------------------------------------------

print("\n===================================")
print("FINAL TRANSCRIPTION")
print("===================================\n")

if transcription.strip() == "":
    print("WARNING: EMPTY TRANSCRIPTION!")
else:
    print(transcription)

print("\n===================================")
print("DONE")
print("===================================")