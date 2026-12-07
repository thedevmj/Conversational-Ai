"""Offline evaluation for the intent matcher.

Splits every dataset into train/test per tag, builds a ChatBot from the train
split, and measures how often it predicts the correct tag on the test split.
Ambiguous patterns (the same text used by more than one intent) are kept in
training only, so they cannot leak into the test set.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from .chatbot import ChatBot


@dataclass(frozen=True)
class IntentMetrics:
    tag: str
    support: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class SliceMetrics:
    name: str
    total: int
    correct: int
    accuracy: float
    fallback_rate: float
    wrong_but_confident: int


@dataclass(frozen=True)
class EvaluationReport:
    accuracy: float
    total: int
    correct: int
    train_patterns: int
    test_patterns: int
    ambiguous_patterns: int
    per_intent: tuple[IntentMetrics, ...]
    confusions: tuple[tuple[str, str, int], ...]
    errors: tuple[tuple[str, str, str], ...]
    slices: tuple[SliceMetrics, ...] = ()
    fallback_reasons: tuple[tuple[str, int], ...] = ()
    accepted: int = 0
    accepted_correct: int = 0
    accepted_precision: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def stratified_split(
    intents: list[dict[str, Any]],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Return ``(train, test, ambiguous_count, skipped_tags)``.

    Intents with fewer than two unambiguous patterns stay in training only.
    """
    rng = random.Random(seed)

    pattern_tags: dict[str, set[str]] = defaultdict(set)
    for intent in intents:
        if intent["tag"] == "fallback":
            continue
        for pattern in intent["patterns"]:
            pattern_tags[pattern].add(intent["tag"])
    ambiguous = {pattern for pattern, tags in pattern_tags.items() if len(tags) > 1}

    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    skipped = 0

    for intent in intents:
        tag = intent["tag"]
        if tag == "fallback":
            train.append(dict(intent))
            continue

        patterns = [p for p in intent["patterns"] if p not in ambiguous]
        rng.shuffle(patterns)

        n_test = max(1, round(len(patterns) * test_size)) if len(patterns) >= 2 else 0
        if n_test == 0:
            skipped += 1

        test_patterns = patterns[:n_test]
        train_patterns = patterns[n_test:]
        train_patterns.extend(p for p in intent["patterns"] if p in ambiguous)

        priority = int(intent.get("priority", 0))
        train.append(
            {
                "tag": tag,
                "patterns": train_patterns,
                "responses": intent["responses"],
                "priority": priority,
            }
        )
        if test_patterns:
            test.append(
                {
                    "tag": tag,
                    "patterns": test_patterns,
                    "responses": intent["responses"],
                    "priority": priority,
                }
            )

    return train, test, len(ambiguous), skipped


def _slice_name(tag: str) -> str:
    return "marine_topic" if tag.startswith("topic_") else "demo_kaggle"


def evaluate(
    intents: list[dict[str, Any]],
    *,
    threshold: float = 0.2,
    imported_threshold: float = 0.35,
    min_token_overlap: float = 0.34,
    reject_unknown_content: bool = True,
    unknown_coverage_floor: float = 0.5,
    expand_synonyms: bool = True,
    test_size: float = 0.2,
    seed: int = 42,
    model_path: str | None = None,
    model_threshold: float | None = None,
) -> EvaluationReport:
    """Train on the train split and score the held-out patterns."""
    train, test, ambiguous, _ = stratified_split(intents, test_size, seed)
    bot = ChatBot(
        intents=train,
        threshold=threshold,
        imported_threshold=imported_threshold,
        min_token_overlap=min_token_overlap,
        reject_unknown_content=reject_unknown_content,
        unknown_coverage_floor=unknown_coverage_floor,
        expand_synonyms=expand_synonyms,
        randomize_responses=False,
        model_path=model_path,
        model_threshold=model_threshold,
    )

    expected: list[str] = []
    actual: list[str] = []
    reasons: list[str] = []
    confidences: list[float] = []
    samples: list[tuple[str, str, str]] = []

    for intent in test:
        for pattern in intent["patterns"]:
            match = bot.predict_intent(pattern)
            predicted = match.tag
            expected.append(intent["tag"])
            actual.append(predicted)
            reasons.append(match.reason)
            confidences.append(match.confidence)
            if predicted != intent["tag"]:
                samples.append((intent["tag"], predicted, pattern))

    true_counts = Counter(expected)
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for gold, guess in zip(expected, actual):
        if gold == guess:
            tp[gold] += 1
        else:
            fn[gold] += 1
            fp[guess] += 1

    per_intent: list[IntentMetrics] = []
    for tag in sorted(true_counts):
        precision = tp[tag] / (tp[tag] + fp[tag]) if tp[tag] + fp[tag] else 0.0
        recall = tp[tag] / (tp[tag] + fn[tag]) if tp[tag] + fn[tag] else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_intent.append(
            IntentMetrics(tag, true_counts[tag], precision, recall, f1)
        )

    confusion_counts = Counter(
        (gold, guess) for gold, guess in zip(expected, actual) if gold != guess
    )
    confusions = tuple(
        (gold, guess, count)
        for (gold, guess), count in confusion_counts.most_common(15)
    )

    correct = sum(tp.values())
    accepted = sum(1 for guess in actual if guess != "fallback")
    accepted_correct = sum(
        1 for gold, guess in zip(expected, actual) if guess != "fallback" and gold == guess
    )
    accepted_precision = accepted_correct / accepted if accepted else 0.0

    slice_names = sorted({_slice_name(tag) for tag in expected})
    slices: list[SliceMetrics] = []
    for name in slice_names:
        idxs = [i for i, tag in enumerate(expected) if _slice_name(tag) == name]
        total = len(idxs)
        slice_correct = sum(1 for i in idxs if expected[i] == actual[i])
        fallbacks = sum(1 for i in idxs if actual[i] == "fallback")
        wrong_confident = sum(
            1
            for i in idxs
            if actual[i] not in {"fallback", expected[i]} and confidences[i] >= threshold
        )
        slices.append(
            SliceMetrics(
                name=name,
                total=total,
                correct=slice_correct,
                accuracy=slice_correct / total if total else 0.0,
                fallback_rate=fallbacks / total if total else 0.0,
                wrong_but_confident=wrong_confident,
            )
        )

    fallback_reasons = tuple(
        (reason, count)
        for reason, count in Counter(r for r in reasons if r != "matched").most_common()
    )

    return EvaluationReport(
        accuracy=correct / len(expected) if expected else 0.0,
        total=len(expected),
        correct=correct,
        train_patterns=sum(len(i["patterns"]) for i in train),
        test_patterns=len(expected),
        ambiguous_patterns=ambiguous,
        per_intent=tuple(per_intent),
        confusions=confusions,
        errors=tuple(samples[:20]),
        slices=tuple(slices),
        fallback_reasons=fallback_reasons,
        accepted=accepted,
        accepted_correct=accepted_correct,
        accepted_precision=accepted_precision,
    )
