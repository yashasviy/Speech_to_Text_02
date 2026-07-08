from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


INTENTS_PATH = "intents.yaml"
NLU_MODEL_ID = "sentence-transformers/LaBSE"
OUTPUT_MODEL_PATH = "models/intent_risk_classifier.joblib"

# Treat HIGH and MEDIUM as dangerous; LOW as not dangerous.
DANGEROUS_LEVELS = {"HIGH", "MEDIUM"}


def normalize_text(text: str) -> str:
    normalized = text.lower().strip()
    normalized = re.sub(r"[^\w\s\u0A00-\u0A7F]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def load_intent_examples(intents_path: str) -> List[Dict[str, object]]:
    path = Path(intents_path)
    if not path.exists():
        raise FileNotFoundError(f"Intents file not found: {intents_path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    intents = data.get("intents", [])
    if not intents:
        raise ValueError("No intents found in intents.yaml")
    return intents


def build_training_rows(intents: List[Dict[str, object]]) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []

    for intent in intents:
        risk_level = str(intent.get("risk_level", "LOW")).upper()
        examples = intent.get("examples", [])
        label = 1 if risk_level in DANGEROUS_LEVELS else 0

        for example in examples:
            normalized = normalize_text(str(example))
            if not normalized:
                continue
            texts.append(normalized)
            labels.append(label)

    if not texts:
        raise ValueError("No valid examples found to train classifier")
    if len(set(labels)) < 2:
        raise ValueError("Need both dangerous and not-dangerous examples to train")

    return texts, labels


def train_risk_classifier() -> None:
    print("=" * 70)
    print("TRAINING INTENT RISK CLASSIFIER (DANGEROUS vs NOT_DANGEROUS)")
    print("=" * 70)

    intents = load_intent_examples(INTENTS_PATH)
    texts, labels = build_training_rows(intents)

    print(f"Examples: {len(texts)}")
    print(f"Dangerous examples: {sum(labels)}")
    print(f"Not-dangerous examples: {len(labels) - sum(labels)}")

    print(f"\nLoading embedding model: {NLU_MODEL_ID}")
    embedder = SentenceTransformer(NLU_MODEL_ID)
    embeddings = embedder.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        embeddings,
        np.array(labels, dtype=np.int32),
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    classifier = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42,
    )
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\nValidation")
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=["NOT_DANGEROUS", "DANGEROUS"]))

    output_path = Path(OUTPUT_MODEL_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": classifier,
            "embedder_model_id": NLU_MODEL_ID,
            "dangerous_levels": sorted(DANGEROUS_LEVELS),
        },
        output_path,
    )

    print(f"Saved classifier to: {output_path}")


if __name__ == "__main__":
    train_risk_classifier()