"""Fine-tuned transformer intent classifier (optional ML path).

This complements the TF-IDF baseline in ``ChatBot``. A model directory is
produced by ``scripts/train_intent_model.py`` and loaded at runtime when
``INTENT_MODEL_PATH`` is configured.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class IntentPrediction:
    tag: str
    confidence: float
    scores: list[tuple[str, float]]


class FineTunedIntentClassifier:
    """Small inference wrapper around a fine-tuned sequence classifier."""

    def __init__(self, model_path: str | Path, *, max_length: int = 64):
        self.model_path = Path(model_path)
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        self.labels = [self.id2label[i] for i in range(len(self.id2label))]

    @property
    def label_count(self) -> int:
        return len(self.labels)

    def predict(self, text: str, *, top_k: int = 3) -> IntentPrediction:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()

        ranked = sorted(
            ((self.id2label[index], float(score)) for index, score in enumerate(probs)),
            key=lambda item: item[1],
            reverse=True,
        )
        top = ranked[: max(1, top_k)]
        return IntentPrediction(tag=top[0][0], confidence=top[0][1], scores=top)

    def predict_many(
        self, texts: list[str], *, batch_size: int = 32, top_k: int = 3
    ) -> list[IntentPrediction]:
        predictions: list[IntentPrediction] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.max_length,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu()
            for row in probs:
                ranked = sorted(
                    ((self.id2label[i], float(score)) for i, score in enumerate(row.tolist())),
                    key=lambda item: item[1],
                    reverse=True,
                )
                top = ranked[: max(1, top_k)]
                predictions.append(IntentPrediction(tag=top[0][0], confidence=top[0][1], scores=top))
        return predictions


def load_intent_classifier(model_path: str | Path | None) -> FineTunedIntentClassifier | None:
    if not model_path:
        return None
    path = Path(model_path)
    if not path.exists():
        return None
    return FineTunedIntentClassifier(path)
