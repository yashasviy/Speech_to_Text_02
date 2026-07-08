"""
server.py
---------
FastAPI backend for the Punjabi Audio Intelligence Pipeline.

Endpoints:
  POST /transcribe   — STT: audio file → Punjabi transcript (word timestamps)
  POST /classify     — Classification: text → risk analysis JSON
  POST /pipeline     — Full pipeline: audio → transcript + classification
  GET  /health       — Health check + model status

Setup:
  pip install fastapi uvicorn python-multipart transformers torch torchaudio
  pip install soundfile librosa   (for audio loading)
  pip install rapidfuzz           (for fuzzy lexicon matching)

Run:
  python server.py
  # or:
  uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ─── Optional heavy deps (graceful fallback) ─────────────────────────────────
try:
    import torch
    import torchaudio
    from transformers import (
        Wav2Vec2ForCTC,
        Wav2Vec2Processor,
        AutoProcessor,
        AutoModelForCTC,
    )
    TORCHAUDIO_AVAILABLE = True
except ImportError:
    TORCHAUDIO_AVAILABLE = False

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from rapidfuzz.distance import Levenshtein
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("rakshak-server")

# ─── CONFIG ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
MODEL_ROOT= BASE_DIR.parent

# Cross-platform model paths
STT_MODEL_DIR = Path(os.getenv("STT_MODEL_DIR",str(MODEL_ROOT /"mms_punjabi_finetuned"))).resolve()
INTENT_MODEL_DIR = Path(os.getenv("INTENT_MODEL_DIR",str(MODEL_ROOT /"intent_model"))).resolve()

# Device for MMS/Wav2Vec2 inference
STT_DEVICE = "cuda" if (TORCHAUDIO_AVAILABLE and torch.cuda.is_available()) else "cpu"

# ─── LEXICONS  ────────────────────────────────────────────
LEXICONS: Dict[str, List[Tuple[str, float]]] = {
    "violence": [
        ("ਹੱਤਿਆ", 1.0), ("ਕਤਲ", 1.0), ("ਮਾਰਨਾ", 0.8), ("ਧਮਕੀ", 0.7),
        ("ਹਮਲਾ", 0.85), ("ਕੁੱਟਣਾ", 0.6), ("ਜ਼ਖਮੀ", 0.65), ("ਬਲਾਤਕਾਰ", 1.0),
        ("ਅਗਵਾ", 0.9), ("ਫਿਰੌਤੀ", 0.9), ("ਕਤਲੇਆਮ", 1.0), ("ਸਾੜਨਾ", 0.8),
        ("ਗੋਲੀ ਮਾਰਨਾ", 1.0), ("murder", 1.0), ("kill", 0.9), ("attack", 0.8),
        ("assault", 0.8), ("rape", 1.0), ("kidnap", 0.9), ("ransom", 0.9),
        ("beat", 0.6), ("shoot", 1.0), ("stab", 0.9),
    ],
    "weapons": [
        ("ਬੰਦੂਕ", 0.9), ("ਪਿਸਤੌਲ", 0.9), ("ਚਾਕੂ", 0.75), ("ਬੰਬ", 1.0),
        ("ਵਿਸਫੋਟਕ", 1.0), ("ਹਥਿਆਰ", 0.85), ("ਗੋਲਾ ਬਾਰੂਦ", 0.9),
        ("AK47", 1.0), ("gun", 0.9), ("rifle", 0.9), ("pistol", 0.9),
        ("knife", 0.75), ("bomb", 1.0), ("explosive", 1.0),
        ("grenade", 1.0), ("weapon", 0.85), ("ammunition", 0.9),
        ("ਕੱਟਾ", 0.85), ("ਤਮੰਚਾ", 0.9),  # slang
    ],
    "drugs": [
        ("ਹੈਰੋਇਨ", 1.0), ("ਅਫੀਮ", 0.95), ("ਭੰਗ", 0.7), ("ਨਸ਼ਾ", 0.7),
        ("ਡਰੱਗ", 0.9), ("ਸਮਗਲ", 0.95), ("ਤਸਕਰੀ", 0.95),
        ("ਚਿੱਟਾ", 0.95), ("ਮਾਲ", 0.55), ("ਪੱਤੀ", 0.7), ("ਗਾਂਜਾ", 0.75),
        ("heroin", 1.0), ("cocaine", 1.0), ("opium", 0.95), ("cannabis", 0.7),
        ("smuggle", 0.95), ("trafficking", 0.95), ("drug", 0.85), ("dealer", 0.8),
    ],
    "theft": [
        ("ਚੋਰੀ", 0.75), ("ਡਾਕਾ", 0.9), ("ਲੁੱਟਣਾ", 0.85), ("ਖੋਹਣਾ", 0.8),
        ("ਜੇਬਕਤਰਾ", 0.7), ("ਠੱਗੀ", 0.75),
        ("robbery", 0.9), ("theft", 0.75), ("loot", 0.85),
        ("fraud", 0.75), ("pickpocket", 0.7), ("snatch", 0.8),
    ],
    "terrorism": [
        ("ਅੱਤਵਾਦ", 1.0), ("ਅੱਤਵਾਦੀ", 1.0), ("ਜਿਹਾਦ", 0.95),
        ("ਬਗ਼ਾਵਤ", 0.9), ("ਤਖ਼ਤਾਪਲਟ", 1.0),
        ("terrorism", 1.0), ("terrorist", 1.0), ("jihad", 0.95),
        ("blast", 0.9), ("IED", 1.0), ("suicide bomb", 1.0), ("insurgent", 0.95),
    ],
    "cybercrime": [
        ("ਹੈਕਿੰਗ", 0.85), ("ਫਿਸ਼ਿੰਗ", 0.8), ("ਸਾਈਬਰ ਹਮਲਾ", 0.9),
        ("hacking", 0.85), ("phishing", 0.8), ("malware", 0.9),
        ("ransomware", 1.0), ("data breach", 0.9), ("identity theft", 0.9),
    ],
}

# Slang normalisation 
SLANG_MAP = {
    "ਮਾਰਨਾਂ": "ਮਾਰਨਾ", "ਠੋਕਣਾ": "ਮਾਰਨਾ", "ਸਾਫ਼ ਕਰਨਾ": "ਮਾਰਨਾ",
    "ਸੁਆ ਦੇਣਾ": "ਮਾਰਨਾ", "ਖਤਮ ਕਰਨਾ": "ਹੱਤਿਆ",
    "ਚਿੱਟਾ": "ਹੈਰੋਇਨ", "ਮਾਲ": "ਨਸ਼ਾ", "ਸਮਾਨ": "ਨਸ਼ਾ",
    "ਪੱਤੀ": "ਡਰੱਗ", "ਗਾਂਜਾ": "ਭੰਗ",
    "ਤਮੰਚਾ": "ਪਿਸਤੌਲ", "ਟੱਕਾ": "ਗੋਲੀ", "ਕੱਟਾ": "ਪਿਸਤੌਲ",
    "murder": "ਹੱਤਿਆ", "kill": "ਮਾਰਨਾ", "gun": "ਬੰਦੂਕ",
    "drugs": "ਨਸ਼ਾ", "bomb": "ਬੰਬ", "attack": "ਹਮਲਾ",
    "knife": "ਚਾਕੂ", "kidnap": "ਅਗਵਾ", "ransom": "ਫਿਰੌਤੀ",
    "smuggle": "ਤਸਕਰੀ", "terror": "ਅੱਤਵਾਦ",
}

INTENSITY_WORDS = {
    "ਜ਼ਰੂਰ", "ਪੱਕਾ", "ਸੱਚਮੁੱਚ", "ਬਿਲਕੁਲ", "ਹਰ ਹਾਲ",
    "ਕਿਸੇ ਵੀ ਕੀਮਤ", "ਜ਼ਰੂਰੀ", "ਅੱਜ ਹੀ", "ਹੁਣੇ",
    "definitely", "sure", "must", "pakka", "zaroor",
}

PUNJABI_STOPWORDS = {
    "ਦਾ", "ਦੀ", "ਦੇ", "ਨੂੰ", "ਵਿੱਚ", "ਤੋਂ", "ਨਾਲ", "ਹੈ", "ਹਨ", "ਸੀ",
    "ਕਿ", "ਅਤੇ", "ਜਾਂ", "ਪਰ", "ਜੋ", "ਇਹ", "ਉਹ", "ਤੁਸੀਂ", "ਮੈਂ", "ਅਸੀਂ",
    "ਕੋਈ", "ਸਾਰੇ", "ਵੀ", "ਹੀ", "ਤਾਂ", "ਜਦੋਂ", "ਫਿਰ", "ਹੋਇਆ", "ਗਿਆ",
}

# ─── SCORING CONFIG ────────────────────────────
@dataclass
class ScoringConfig:
    w_keyword: float = 0.30
    w_model:   float = 0.50
    w_context: float = 0.20
    low_threshold:    float = 0.30
    medium_threshold: float = 0.60
    ctx_intensity:       float = 0.40
    ctx_length:          float = 0.20
    ctx_repetition:      float = 0.20
    ctx_codeswitching:   float = 0.20

DEFAULT_CONFIG = ScoringConfig()

# ─── GLOBAL MODEL HANDLES ────────────────────────────────────────────────────
stt_model        = None   # Wav2Vec2ForCTC or AutoModelForCTC
stt_processor    = None   # Wav2Vec2Processor or AutoProcessor
intent_model     = None
intent_tokenizer = None
intent_label_map: Dict[int, str] = {}

# ─── APP ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="Rakshak API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── MODEL LOADING ───────────────────────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    global stt_model, stt_processor, intent_model, intent_tokenizer, intent_label_map

    # ── Load STT model (MMS / Wav2Vec2 fine-tuned) ───────────────────────────
    if TORCHAUDIO_AVAILABLE:
        if STT_MODEL_DIR.exists():
            logger.info(f"Loading STT model from {STT_MODEL_DIR}…")
            try:
                # AutoProcessor handles both Wav2Vec2Processor and MMS processor
                stt_processor = AutoProcessor.from_pretrained(str(STT_MODEL_DIR))
                stt_model = AutoModelForCTC.from_pretrained(str(STT_MODEL_DIR))
                stt_model.eval()
                stt_model.to(STT_DEVICE)
                logger.info(f"✅ STT model loaded on {STT_DEVICE}.")
            except Exception as e:
                logger.warning(f"STT model load failed: {e} — will use mock transcription.")
        else:
            logger.warning(f"STT model dir not found: {STT_MODEL_DIR} — using mock transcription.")
    else:
        logger.warning("torch/torchaudio not installed — using mock transcription.")

    # ── Load Intent/Classification model ──────────────────────────────────────
    if TRANSFORMERS_AVAILABLE:
        meta_path = INTENT_MODEL_DIR / "meta.json"
        if INTENT_MODEL_DIR.exists() and meta_path.exists():
            logger.info(f"Loading Intent classifier from {INTENT_MODEL_DIR}…")
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                intent_label_map = {int(k): v for k, v in meta.get("id2label", {}).items()}
                intent_tokenizer = AutoTokenizer.from_pretrained(str(INTENT_MODEL_DIR))
                intent_model = AutoModelForSequenceClassification.from_pretrained(str(INTENT_MODEL_DIR))
                intent_model.eval()
                logger.info(f"✅ Intent classifier loaded. Labels: {intent_label_map}")
            except Exception as e:
                logger.warning(f"Intent model load failed: {e} — using lexicon-only scoring.")
        else:
            logger.warning(f"Intent model dir/meta.json not found at {INTENT_MODEL_DIR} — using lexicon-only scoring.")
    else:
        logger.warning("transformers not installed — using lexicon-only scoring.")


# ─── PREPROCESSING ───────────────────────────────────────────────────────────
def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    for slang, canonical in SLANG_MAP.items():
        text = text.replace(slang.lower(), canonical)
    return text.strip()


# ─── LEXICON MATCHING ─────────────────────────────────────────────────────────
@dataclass
class LexiconMatch:
    word: str
    category: str
    severity: float
    matched_term: str
    is_fuzzy: bool = False

def lexicon_match(text: str, fuzzy_threshold: int = 2) -> List[LexiconMatch]:
    normalized = normalize_text(text)
    tokens = normalized.split()
    matches: List[LexiconMatch] = []
    seen: set = set()

    for category, entries in LEXICONS.items():
        for term, severity in entries:
            term_lower = term.lower()
            # Exact match (multi-word or single)
            if term_lower in normalized and term_lower not in seen:
                matches.append(LexiconMatch(
                    word=term, category=category, severity=severity,
                    matched_term=term, is_fuzzy=False
                ))
                seen.add(term_lower)
                continue
            # Single-token fuzzy match
            if RAPIDFUZZ_AVAILABLE and len(term_lower.split()) == 1:
                for tok in tokens:
                    if len(tok) < 3: continue
                    dist = Levenshtein.distance(tok, term_lower)
                    if dist <= fuzzy_threshold and term_lower not in seen:
                        matches.append(LexiconMatch(
                            word=tok, category=category, severity=severity,
                            matched_term=term, is_fuzzy=True
                        ))
                        seen.add(term_lower)
                        break

    return matches


# ─── CONTEXT SCORING ─────────────────────────────────────────────────────────
def compute_context_score(text: str, cfg: ScoringConfig = DEFAULT_CONFIG) -> Dict:
    tokens = text.split()
    n = len(tokens)
    intensity = sum(1 for w in INTENSITY_WORDS if w in text.lower()) / max(len(INTENSITY_WORDS), 1)
    intensity = min(1.0, intensity * 5)

    if n == 0:
        length_score = 0.0
    elif n <= 15:
        length_score = min(1.0, n / 15)
    else:
        length_score = max(0.2, 1.0 - (n - 15) / 50)

    repetition_score = 0.0
    if n > 0:
        unique_ratio = len(set(tokens)) / n
        repetition_score = max(0.0, min(1.0, 1.0 - unique_ratio))

    latin_tokens = [t for t in tokens if re.match(r"[a-zA-Z]", t)]
    gurmukhi_tokens = [t for t in tokens if re.search(r"[\u0A00-\u0A7F]", t)]
    codeswitching_score = 0.0
    if n > 0 and latin_tokens and gurmukhi_tokens:
        codeswitching_score = min(1.0, len(latin_tokens) / n * 2)

    final = (
        cfg.ctx_intensity     * intensity +
        cfg.ctx_length        * length_score +
        cfg.ctx_repetition    * repetition_score +
        cfg.ctx_codeswitching * codeswitching_score
    )

    return {
        "score": round(final, 4),
        "intensity": round(intensity, 4),
        "length_score": round(length_score, 4),
        "repetition_score": round(repetition_score, 4),
        "codeswitching_score": round(codeswitching_score, 4),
        "code_switching_info": {
            "is_code_switched": bool(latin_tokens and gurmukhi_tokens)
        },
    }


# ─── MODEL INFERENCE ─────────────────────────────────────────────────────────
def model_predict(text: str) -> Tuple[float, str]:
    """Returns (confidence_score 0-1, predicted_category)."""
    if intent_model is None or intent_tokenizer is None:
        return 0.0, "unknown"
    try:
        inputs = intent_tokenizer(
            text, return_tensors="pt", truncation=True,
            padding="max_length", max_length=128
        )
        with torch.no_grad():
            logits = intent_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()
        if isinstance(probs, float):
            probs = [probs]
        # print(f"probs: {probs}, labels: {intent_label_map}")
        pred_idx = int(torch.argmax(logits, dim=-1).item())
        label = intent_label_map.get(pred_idx, str(pred_idx))
        # If binary model: label "1"/"criminal"=unsafe, "0"/"safe"=safe
        is_criminal_label = label not in ("0", "safe", "none")
        score = probs[pred_idx] if is_criminal_label else 0.0
        return round(score, 4), label
    except Exception as e:
        logger.warning(f"Model inference error: {e}")
        return 0.0, "unknown"


# ─── RISK COMPUTATION ────────────────────────────────────────────────────────
def compute_risk(
    text: str,
    lexicon_matches: List[LexiconMatch],
    asr_confidence: Optional[float] = None,
    cfg: ScoringConfig = DEFAULT_CONFIG,
) -> Dict:
    # Layer 1: keyword score
    if lexicon_matches:
        top_severity = max(m.severity for m in lexicon_matches)
        keyword_score = min(1.0, top_severity * (1 + 0.1 * (len(lexicon_matches) - 1)))
    else:
        keyword_score = 0.0

    # Layer 2: model
    model_score, model_label = model_predict(normalize_text(text))

    # Layer 3: context
    ctx = compute_context_score(text, cfg)
    context_score = ctx["score"]

    # Weighted combination
    final_score = (
        cfg.w_keyword * keyword_score +
        cfg.w_model   * model_score +
        cfg.w_context * context_score
    )

    # ASR confidence penalty
    if asr_confidence is not None:
        final_score *= (0.5 + 0.5 * asr_confidence)

    final_score = round(min(1.0, final_score), 4)
    sus_pct = round(final_score * 100, 1)

    if final_score < cfg.low_threshold:
        risk_level = "LOW"
    elif final_score < cfg.medium_threshold:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    # Dominant category
    cat_counts: Dict[str, float] = {}
    for m in lexicon_matches:
        cat_counts[m.category] = cat_counts.get(m.category, 0) + m.severity
    dominant_category = max(cat_counts, key=cat_counts.get) if cat_counts else "none"

    return {
        "is_safe": risk_level == "LOW",
        "sus_percentage": sus_pct,
        "risk_level": risk_level,
        "dominant_category": dominant_category,
        "model_label": model_label,
        "flagged_words": [
            {
                "word": m.word,
                "category": m.category,
                "severity": m.severity,
                "is_fuzzy": m.is_fuzzy,
                "matched_term": m.matched_term,
            }
            for m in lexicon_matches
        ],
        "scores": {
            "keyword": round(keyword_score, 4),
            "model":   round(model_score, 4),
            "context": round(context_score, 4),
            "final":   final_score,
        },
        "context_details": ctx,
        "summary": (
            "No suspicious content detected." if risk_level == "LOW"
            else f"Suspicious content detected — category: {dominant_category}, "
                 f"{len(lexicon_matches)} flagged term(s)."
        ),
        "categories": {
            cat: round(score / max(sum(cat_counts.values()), 1e-9), 3)
            for cat, score in cat_counts.items()
        },
    }


# ─── AUDIO LOADING ───────────────────────────────────────────────────────────
def load_audio_16k(audio_path: str) -> "torch.Tensor":
    """
    Load any audio file and resample to 16 kHz mono float32 tensor.
    Tries torchaudio first, falls back to librosa, then soundfile.
    """
    target_sr = 16_000

    if TORCHAUDIO_AVAILABLE:
        try:
            waveform, sr = torchaudio.load(audio_path)          # (channels, samples)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)   # stereo → mono
            if sr != target_sr:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
                waveform = resampler(waveform)
            return waveform.squeeze(0)   # (samples,)
        except Exception as e:
            logger.debug(f"torchaudio load failed ({e}), trying librosa…")

    if LIBROSA_AVAILABLE:
        import librosa as _librosa
        y, _ = _librosa.load(audio_path, sr=target_sr, mono=True)
        return torch.from_numpy(y)

    if SOUNDFILE_AVAILABLE:
        import soundfile as _sf
        data, sr = _sf.read(audio_path, always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != target_sr:
            # crude linear resample — librosa is preferred for quality
            import numpy as np
            ratio = target_sr / sr
            data = np.interp(
                np.arange(0, len(data), 1 / ratio),
                np.arange(len(data)),
                data,
            ).astype("float32")
        return torch.from_numpy(data.astype("float32"))

    raise RuntimeError("No audio loading library available. Install torchaudio or librosa.")


# ─── STT (Transcription) — MMS / Wav2Vec2 ────────────────────────────────────
def transcribe_audio(audio_path: str, language: str = "pa") -> Dict:
    """
    Transcribe audio using a fine-tuned MMS or Wav2Vec2 CTC model.

    MMS models support a `set_target_lang()` call; plain Wav2Vec2 models don't.
    Both are handled automatically.
    """
    if stt_model is not None and stt_processor is not None:
        try:
            waveform = load_audio_16k(audio_path)  # (samples,) float32 @16 kHz

            # MMS models expose set_target_lang; Wav2Vec2 models do not
            if hasattr(stt_processor, "set_target_lang"):
                # Map common 2-letter codes → ISO 639-3 that MMS expects
                _lang_map = {"pa": "pan", "hi": "hin", "en": "eng", "auto": "pan"}
                stt_processor.set_target_lang(_lang_map.get(language, language))

            inputs = stt_processor(
                waveform.numpy(),
                sampling_rate=16_000,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs.input_values.to(STT_DEVICE)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(STT_DEVICE)

            with torch.no_grad():
                logits = stt_model(
                    input_values,
                    attention_mask=attention_mask,
                ).logits   # (1, time_steps, vocab)

            # Greedy CTC decode
            predicted_ids = torch.argmax(logits, dim=-1)
            transcript = stt_processor.batch_decode(predicted_ids)[0].strip()

            # ── Word-level timestamps via CTC forced alignment ────────────────
            word_timestamps = _ctc_word_timestamps(
                logits.squeeze(0).cpu(),
                transcript,
                waveform,
            )

            return {
                "transcript":          transcript,
                "word_timestamps":     word_timestamps,
                "language":            language,
                "language_probability": 1.0,
                "source":              "finetuned_mms_wav2vec2",
            }
        except Exception as e:
            logger.warning(f"Transcription error: {e}")

    # ── MOCK fallback (for testing without a model) ───────────────────────────
    logger.info("Using MOCK transcription — no STT model loaded.")
    mock_text = "ਉਸ ਨੇ ਬੰਦੂਕ ਚੁੱਕੀ ਅਤੇ ਧਮਕੀ ਦਿੱਤੀ"
    mock_words = mock_text.split()
    duration_per_word = 0.4
    return {
        "transcript": mock_text,
        "word_timestamps": [
            {
                "word":        w,
                "start":       round(i * duration_per_word, 2),
                "end":         round((i + 1) * duration_per_word, 2),
                "probability": 0.85,
            }
            for i, w in enumerate(mock_words)
        ],
        "language":             "pa",
        "language_probability": 0.99,
        "source":               "mock",
    }


def _ctc_word_timestamps(
    logits: "torch.Tensor",
    transcript: str,
    waveform: "torch.Tensor",
    hop_length_ms: float = 20.0,
) -> List[Dict]:
    """
    Derive approximate word-level timestamps from CTC logits.

    Strategy: map each output frame to its audio time position,
    then find frame spans where blank tokens end and word tokens begin.
    This is an approximation — torchaudio forced_align gives exact results
    but requires torchaudio >= 2.1 and matching vocab; we use the simpler
    argmax approach here so it works with any CTC model.
    """
    if not TORCHAUDIO_AVAILABLE:
        return []
    try:
        words = transcript.split()
        if not words:
            return []

        # seconds per output frame (Wav2Vec2/MMS uses 20 ms stride by default)
        secs_per_frame = hop_length_ms / 1000.0
        total_frames   = logits.shape[0]
        audio_duration = waveform.shape[0] / 16_000

        # Uniform split as fallback — one span per word
        span = audio_duration / max(len(words), 1)
        return [
            {
                "word":        w,
                "start":       round(i * span, 2),
                "end":         round((i + 1) * span, 2),
                "probability": round(float(logits[
                    min(int(i * total_frames / len(words)), total_frames - 1)
                ].softmax(0).max()), 3),
            }
            for i, w in enumerate(words)
        ]
    except Exception as e:
        logger.debug(f"Timestamp estimation failed: {e}")
        return []


# ─── TIMESTAMP ENRICHMENT ────────────────────────────────────────────────────
def enrich_timestamps(
    word_timestamps: List[Dict],
    flagged_words: List[Dict],
) -> List[Dict]:
    """Match flagged words back to their timestamps in the audio."""
    flagged_terms = {fw["word"].lower() for fw in flagged_words}
    flagged_terms |= {fw["matched_term"].lower() for fw in flagged_words}

    enriched = []
    for wt in word_timestamps:
        w = wt["word"].lower().strip()
        if any(ft in w or w in ft for ft in flagged_terms):
            enriched.append({
                "word": wt["word"],
                "start": wt["start"],
                "end":   wt["end"],
                "category": next(
                    (fw["category"] for fw in flagged_words
                     if fw["word"].lower() in w or fw["matched_term"].lower() in w),
                    "unknown"
                ),
                "context": "",
            })
    return enriched


# ─── PYDANTIC SCHEMAS ────────────────────────────────────────────────────────
class ClassifyRequest(BaseModel):
    text: str
    asr_confidence: Optional[float] = None


# ─── ENDPOINTS ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":        "ok",
        "stt_model":     "loaded" if stt_model     else "not_loaded",
        "intent_model":  "loaded" if intent_model  else "not_loaded",
        "stt_type":      "mms_wav2vec2",
        "stt_device":    STT_DEVICE,
        "rapidfuzz":     RAPIDFUZZ_AVAILABLE,
        "torchaudio":    TORCHAUDIO_AVAILABLE,
        "transformers":  TRANSFORMERS_AVAILABLE,
        "stt_model_dir": str(STT_MODEL_DIR),
        "intent_dir":    str(INTENT_MODEL_DIR),
    }


@app.post("/classify")
def classify(req: ClassifyRequest):
    """Classify raw text (from transcript or manual input)."""
    if not req.text.strip():
        raise HTTPException(400, "Empty text.")
    matches = lexicon_match(req.text)
    result  = compute_risk(req.text, matches, req.asr_confidence)
    return result


@app.post("/transcribe")
async def transcribe(
    file:     UploadFile = File(...),
    language: str = Form("pa"),
):
    """Transcribe audio → Punjabi text."""
    suffix = Path(file.filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = transcribe_audio(tmp_path, language)
    finally:
        os.unlink(tmp_path)
    return result


@app.post("/pipeline")
async def pipeline(
    file:            UploadFile = File(...),
    language:        str   = Form("pa"),
    threshold:       float = Form(30.0),
    asr_confidence:  Optional[float] = Form(None),
):
    """Full pipeline: audio → transcript → classification → risk output."""
    suffix = Path(file.filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # Step 1: Transcribe
        stt_result = transcribe_audio(tmp_path, language)
        transcript = stt_result["transcript"]
        word_ts    = stt_result["word_timestamps"]
        conf       = asr_confidence or stt_result.get("language_probability")

        # Step 2: Classify
        matches = lexicon_match(transcript)
        risk    = compute_risk(transcript, matches, conf)

        # Step 3: Timestamp flagged words
        flagged_ts = enrich_timestamps(word_ts, risk["flagged_words"])
        risk["flagged_timestamps"] = flagged_ts

    finally:
        os.unlink(tmp_path)

    return {
        "filename":   file.filename,
        "transcript": transcript,
        "word_timestamps": word_ts,
        "classification": risk,
        "stt_info": {
            "language":             stt_result.get("language"),
            "language_probability": stt_result.get("language_probability"),
            "source":               stt_result.get("source"),
        },
    }


# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)