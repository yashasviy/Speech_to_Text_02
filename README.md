# 🛡️ Rakshak ASR — Punjabi Audio Intelligence Pipeline

> An automated surveillance pipeline for law enforcement: converts Punjabi telephonic audio into text and performs deep linguistic analysis to identify criminal intent.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-Academic-orange.svg)]()

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Running the Pipeline](#running-the-pipeline)
- [API Reference](#api-reference)
- [End-to-End Workflow](#end-to-end-workflow)
- [Fallback Behavior](#fallback-behavior)
- [Hardware Reference](#hardware-reference)
- [Model Benchmarks](#model-benchmarks)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Contact](#contact)

---

## Overview

Rakshak ASR operates in two phases:

| Phase | Input | Model | Output |
|-------|-------|-------|--------|
| **Phase 1 — STT** | Raw Audio (`.wav` / `.mp3`) | Fine-tuned Meta MMS-1B | Punjabi Transcript + Word Timestamps |
| **Phase 2 — NLU** | Transcript Text | Fine-tuned MuRIL + Fuzzy Lexicon | Risk Score & Intent Category |

**Key Metrics:**
- 📉 **30.91% WER** — 50% improvement over prior benchmark (60% WER)
- ⚡ CUDA inference with automatic CPU fallback
- 🔤 Full Gurmukhi Unicode support with code-switching detection (English/Hindi terms)

---

## Features

- Punjabi Speech-to-Text using fine-tuned Meta MMS-1B (1B parameter model)
- Criminal intent classification using fine-tuned MuRIL
- Hybrid threat scoring: fuzzy lexicon matching + semantic intent analysis
- Word-level timestamps mapped to flagged keywords (for legal evidence tracking)
- Code-switch detection across Punjabi, Hindi, and English
- Web dashboard for audio upload and real-time analysis
- CUDA acceleration with automatic CPU fallback
- REST API via FastAPI
- JSON and text report export for downstream law enforcement workflows

---

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.9+ | Virtual environment strongly recommended |
| FFmpeg | Any recent | Required for audio decoding |
| CUDA | Optional | Recommended for speed; CPU fallback available |
| Node.js | Optional | Only needed if modifying the frontend build |

---

## Quick Start

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/sahithi206/Speech_to_Text_02.git
cd Speech_to_Text_02

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install all dependencies
pip install -r requirements.txt
```

### 2. Install FFmpeg

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html and add to PATH

# Verify installation
ffmpeg -version
```

### 3. Download Fine-Tuned Models

Download both models from the [Google Drive link](https://drive.google.com/drive/folders/17weOVTbcRzoaRfmSM30DVg8SsgAdvdA-?usp=sharing) and place them in the project root:

```
rakshak-asr/
├── mms_punjabi_finetuned/     ← Phase 1: STT Model (Meta MMS-1B base)
├── intent_model/              ← Phase 2: MuRIL Intent Classifier
├── app/
│   ├── server.py
│   └── punjabi_stt_classifier.html
└── requirements.txt
```

### 4. (Optional) Configure Model Paths via `.env`

Create a `.env` file in the project root:

```env
STT_MODEL_DIR=./mms_punjabi_finetuned
INTENT_MODEL_DIR=./intent_model
```

Then install dotenv support:

```bash
pip install python-dotenv
```

### 5. Launch the Backend

```bash
python app/server.py
```

The FastAPI server starts at **http://localhost:8000**

### 6. Open the Frontend

Open `app/punjabi_stt_classifier.html` in any modern browser — no additional server needed.

---

## Project Structure

```
rakshak-asr/
│
├── app/
│   ├── server.py                      # FastAPI backend — main orchestrator
│   ├── punjabi_stt_classifier.html    # Frontend UI (web dashboard)
│   ├── mms_test.py                    # Standalone MMS model test script
│   └── requirements.txt               # App-specific dependencies
│
├── preprocess/
│   ├── audio_augmentation.py          # Noise injection, bandpass filter, resampling
│   ├── simple_split.py                # 80/20 train/test CSV split logic
│   └── summary.py                     # Dataset statistics
│
├── train_scripts/
│   ├── finetune_mms.py                # MMS-1B fine-tuning on LDCIL dataset
│   ├── train_asr.py                   # General ASR training loop
│   ├── train_intent_risk_classifier.py # MuRIL intent model training
│   └── Train_vakyansh.py              # Vakyansh baseline training (benchmark)
│
├── test_scripts/
│   ├── evaluate_mms.py                # MMS WER evaluation
│   ├── evaluate_model.py              # General model evaluation
│   ├── evaluate_cpu.py                # CPU inference evaluation
│   ├── evaluate_drishti_model.py      # Drishti baseline evaluation
│   └── evaluate_vakyansh.py           # Vakyansh WER evaluation
│
├── dataset/
│   ├── train.csv                      # Training split metadata
│   ├── test.csv                       # Test split metadata
│   ├── all_data.csv                   # Full dataset metadata
│   └── audio/                         # Sample audio files (LDCIL)
│
├── mms_punjabi_finetuned/             # [Download] Fine-tuned STT model weights
├── intent_model/                      # [Download] Fine-tuned MuRIL model weights
│
├── phase2.ipynb                       # Intent classification & risk scoring notebook
├── preprocessing.py                   # Phase 2 normalization logic (exported from notebook)
├── requirements.txt                   # Root-level dependencies
├── .gitignore
└── README.md
```

---

## Running the Pipeline

### Option A — Web UI (Recommended)

1. Start the server: `python app/server.py`
2. Open `app/punjabi_stt_classifier.html` in your browser
3. Upload a `.wav` or `.mp3` audio file
4. View the Gurmukhi transcript, flagged keywords, scoring breakdown, and threat score

### Option B — API (Direct)

```bash
# Full audio analysis
curl -X POST http://localhost:8000/pipeline \
  -F "file=@your_audio.wav" \
  -F "language=pa" \
  -F "threshold=30"

# Text-only classification
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "ਤੁਹਾਡਾ ਪੰਜਾਬੀ ਟੈਕਸਟ ਇੱਥੇ"}'

# Health check
curl http://localhost:8000/health
```

### Option C — Phase 2 Notebook (Development / Research)

```bash
jupyter notebook phase2.ipynb
```

1. Paste a Phase 1 transcript into the input cell
2. Run all cells sequentially
3. Inspect normalization, intent classification, and the final threat score
4. Refined logic from this notebook populates `lexicon_match` and `compute_risk` in `server.py`

---

## API Reference

### `POST /pipeline`
Full end-to-end analysis from audio.

- **Content-Type:** `multipart/form-data`
- **Parameters:**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | audio file | required | `.wav` or `.mp3` |
| `language` | string | `"pa"` | Language code (Punjabi) |
| `threshold` | int | `30` | Minimum confidence threshold (0–100) |

- **Response (200 OK):**

```json
{
  "transcript": "ਪੂਰਾ ਟੈਕਸਟ ਇੱਥੇ...",
  "flagged_words": [
    { "word": "ਹਥਿਆਰ", "category": "Weapons", "timestamp_start": 0.0, "timestamp_end": 0.5 }
  ],
  "threat_score": 0.446,
  "risk_level": "Moderate",
  "intent_category": "Violence",
  "asr_confidence": 0.81
}
```

---

### `POST /classify`
Text-only intent classification (no audio required).

- **Content-Type:** `application/json`
- **Body:**

```json
{ "text": "ਤੁਹਾਡਾ ਪੰਜਾਬੀ ਟੈਕਸਟ ਇੱਥੇ" }
```

- **Response (200 OK):**

```json
{
  "intent_category": "Narcotics",
  "risk_score": 0.73,
  "flagged_keywords": ["ਚਿੱਟਾ"],
  "model_confidence": 0.89
}
```

---

### `GET /health`
Returns loaded model status and system memory usage.

- **Response (200 OK):**

```json
{
  "status": "ok",
  "stt_model_loaded": true,
  "intent_model_loaded": true,
  "device": "cuda",
  "memory_used_mb": 4821
}
```

---

## End-to-End Workflow

```
Audio File (.wav/.mp3)
        │
        ▼
[Phase 1 — STT]
  Resample to 16kHz → Load MMS Punjabi Adapter → Feature Extraction
  → CTC Decoding → Punjabi Transcript + Word-Level Timestamps
        │
        ▼
[Phase 2 — NLU]
  Unicode Normalization (NFC) → Stop-word Removal → Code-Switch Detection
  → Fuzzy Lexicon Match (RapidFuzz / Levenshtein) → MuRIL Intent Classification
  → Threat Score (0–1) with Severity Weighting
        │
        ▼
[Delivery]
  JSON: { transcript, flagged_words, timestamps, threat_score, risk_level }
        │
        ▼
[Export]
  JSON Report  |  Text Report  |  Copy Transcript (Gurmukhi)
```

---

## Fallback Behavior

The system is designed to remain operational under suboptimal conditions:

| Condition | Fallback Action |
|-----------|----------------|
| ASR confidence < 0.5 | Activates "Heavy Fuzzy Matching" mode for stronger phonetic matching |
| No GPU detected | Automatically switches to CPU inference (higher latency) |
| MuRIL classifier uncertain | Defaults to keyword-only risk scoring to prevent missed detections |

---

## Hardware Reference

| Component | Spec |
|-----------|------|
| Phase 1 Training | 40GB NVIDIA A100 |
| Phase 2 Training | Kaggle GPU (T4 × 2) / CPU clusters |
| Inference | CUDA (with automatic CPU fallback) |
| Backend | FastAPI on `localhost:8000` |
| Frontend | HTML + JavaScript |

---

## Model Benchmarks

### Phase 1 — Speech-to-Text (WER = lower is better)

| Model | WER | Notes |
|-------|-----|-------|
| Whisper Small | ~72.98% | Baseline test |
| Whisper Large-V2 (Punjabi) | ~63.57% | Prior senior project benchmark |
| **Meta MMS-1B (Ours)** | **30.91%** | ✅ 50% improvement — selected backbone |

### Phase 2 — Intent Classification

| Model | Training Data | Platform |
|-------|--------------|----------|
| Fine-tuned MuRIL | Web-scraped Punjabi news (criminal vocabulary + slang) | Kaggle GPU T4×2 
---

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `RuntimeError: CUDA out of memory` | MMS/MuRIL are large models | Reduce batch size or set `device="cpu"` in `server.py` |
| `FileNotFoundError: ffmpeg` | FFmpeg not installed or not in PATH | Install FFmpeg and verify with `ffmpeg -version` |
| Poor transcription accuracy | Audio not 16kHz or too noisy | Verify `librosa` resampling is working in Phase 1 |
| Gurmukhi rendering issues | Text encoding mismatch | Ensure browser/HTML is set to UTF-8 with Gurmukhi font support |
| `ModuleNotFoundError` | Missing dependencies | Re-run `pip install -r requirements.txt` inside your venv |
| Model not found on startup | Models not downloaded or wrong path | Verify Drive download and check `.env` paths |
| `JSONDecodeError` on API response | Audio too short or silent | Ensure audio file has at least 1–2 seconds of speech |

---
## Known Limitations

The current implementation of the Punjabi Audio Intelligence Pipeline has several limitations that may affect performance and real-world deployment.

- **Limited Punjabi Datasets:** Available Punjabi speech and text datasets are limited in size and diversity, reducing accuracy for rare, domain-specific, or conversational vocabulary.

- **Speech Recognition Errors:** ASR performance is affected by regional accents, telephonic audio quality, background noise, and informal speech. Transcription errors can impact downstream analysis.

- **Error Propagation:** Since the system follows a sequential pipeline (**Audio → Transcription → Intent Classification**), errors in speech recognition directly affect intent prediction accuracy.

- **Weakly Supervised Labels:** Intent classification relies on keyword-based labeling due to the absence of annotated Punjabi crime datasets, which may result in false positives and limited contextual understanding.

- **Domain Mismatch:** The classifier was trained on formal Punjabi news text but is intended for conversational speech, reducing effectiveness in real-world telephonic communication.

- **Slang and Code-Switching:** The system may struggle with Punjabi-English mixed language, slang, coded terms, or indirect expressions of intent.

- **Computational Constraints:** Large ASR models require high GPU memory, leading to training and inference limitations on resource-constrained hardware.

---

## Contact

| Name | Phone | Email |
|------|-------|-------|
| Sunkari Sahithi | +91 79819 46114 | sahithisunkari4@gmail.com |
| Yashasvi Yadav | +91 93545 07652 | yashasviyadav04@gmail.com |

---

## Resources

- 📁 **GitHub Repository:** [Speech_to_Text_02](https://github.com/sahithi206/Speech_to_Text_02)
- 📦 **Models & Dataset:** [Google Drive](https://drive.google.com/drive/folders/17weOVTbcRzoaRfmSM30DVg8SsgAdvdA-?usp=sharing)
- 📖 **Meta MMS Model:** [facebook/mms-1b-all]
- 📖 **MuRIL Model:** [google/muril-base-cased]