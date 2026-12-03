"""Intent matching with TF-IDF and cosine similarity.

The "training" step is deliberately simple: every example pattern in the
dataset(s) becomes a document. At query time we vectorize the user's message
with the same vectorizer and pick the most similar document. Its intent tag
determines which response group we choose from.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .datasets import DEFAULT_DATASETS, Source, load_intents
from .preprocessing import normalize

DEFAULT_INTENTS = Path(__file__).resolve().parent.parent / "intents.json"


@dataclass(frozen=True)
class IntentMatch:
    """Result of classifying a single user message."""

    tag: str
    confidence: float
    responses: tuple[str, ...]
    reason: str = "matched"

    @property
    def matched(self) -> bool:
        """True when the score cleared the confidence threshold."""
        return self.tag != "fallback"


class ChatBot:
    """A small intent-based chatbot.

    Args:
        intents_path: JSON file, CSV file, folder, or list of those. Multiple
            datasets are merged by intent tag.
        threshold: Minimum cosine similarity for hand-written (JSON) intents.
        imported_threshold: Higher cutoff for imported (CSV) intents, which
            contain noisier patterns and must not steal generic questions.
        use_stopwords: Whether to drop stopwords during preprocessing.
        randomize_responses: Pick a random response from the intent instead
            of always returning the first one (set False in tests).
        intents: Pre-loaded intents (used by the evaluation harness); skips
            reading ``intents_path`` when provided.
    """

    def __init__(
        self,
        intents_path: Source = DEFAULT_DATASETS,
        threshold: float = 0.2,
        imported_threshold: float = 0.35,
        use_stopwords: bool = True,
        randomize_responses: bool = True,
        min_token_overlap: float = 0.34,
        reject_unknown_content: bool = True,
        *,
        intents: list[dict[str, Any]] | None = None,
    ) -> None:
        self.intents_path = intents_path
        self.threshold = threshold
        self.imported_threshold = imported_threshold
        self.use_stopwords = use_stopwords
        self.randomize_responses = randomize_responses
        self.min_token_overlap = min_token_overlap
        self.reject_unknown_content = reject_unknown_content

        self.intents = intents if intents is not None else load_intents(intents_path)
        self.responses_by_tag = {
            intent["tag"]: tuple(intent["responses"]) for intent in self.intents
        }
        if "fallback" not in self.responses_by_tag:
            raise ValueError("Datasets must define a 'fallback' intent")

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self._fit()

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def _clean(self, text: str) -> str:
        return normalize(text, remove_stopwords=self.use_stopwords)

    _QUESTION_WORDS = {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "can",
        "could",
        "would",
        "should",
        "will",
        "does",
        "did",
        "tell",
        "explain",
        "please",
    }

    @staticmethod
    def _meaningful_tokens(tokens: set[str]) -> set[str]:
        return {token for token in tokens if len(token) > 2}

    def _quality_guard(
        self, raw_tokens: set[str], cleaned_tokens: set[str], pattern_index: int
    ) -> str | None:
        if not cleaned_tokens:
            return "empty"

        overlap = cleaned_tokens & self._pattern_tokens[pattern_index]
        coverage = len(overlap) / len(cleaned_tokens)
        pattern_tokens = self._pattern_tokens[pattern_index]

        if coverage < self.min_token_overlap and len(overlap) < 2:
            return "low_overlap"

        # Single-token matches are fragile when the pattern is longer/more specific.
        # Allow very short fixed intents (greetings/thanks/goodbyes) where one token
        # is the whole meaning.
        if (
            len(cleaned_tokens) == 1
            and len(pattern_tokens) >= 2
            and not (
                self._priorities[pattern_index]
                and len(self.responses_by_tag[self._tags[pattern_index]]) <= 5
            )
        ):
            return "low_overlap"

        if not self.reject_unknown_content:
            return None

        meaningful_raw = self._meaningful_tokens(raw_tokens)
        meaningful_cleaned = self._meaningful_tokens(cleaned_tokens)
        unknown = (meaningful_raw - self._known_tokens) - self._QUESTION_WORDS
        missing = meaningful_cleaned - overlap

        if (
            len(meaningful_raw) >= 2
            and len(meaningful_cleaned) <= 1
            and unknown
        ):
            return "unknown_content"
        if unknown and missing and coverage < 0.75:
            return "unknown_content"
        return None

    def _fit(self) -> None:
        documents: list[str] = []
        tags: list[str] = []
        priorities: list[int] = []
        pattern_tokens: list[set[str]] = []
        exact_map: dict[str, set[str]] = {}
        exact_priority: dict[str, int] = {}

        for intent in self.intents:
            if intent["tag"] == "fallback":
                continue
            priority = int(intent.get("priority", 0))
            for pattern in intent["patterns"]:
                cleaned = self._clean(pattern)
                if cleaned:
                    documents.append(cleaned)
                    tags.append(intent["tag"])
                    priorities.append(priority)
                    pattern_tokens.append(set(cleaned.split()))
                    exact_map.setdefault(cleaned, set()).add(intent["tag"])
                    exact_priority[cleaned] = max(priority, exact_priority.get(cleaned, 0))

        if not documents:
            raise ValueError("No non-empty patterns found in intents.json")

        self._tags = tags
        self._priorities = priorities
        self._pattern_tokens = pattern_tokens
        self._pattern_matrix = self._vectorizer.fit_transform(documents)
        self._known_tokens = set(self._vectorizer.vocabulary_.keys())
        # Only unambiguous exact patterns get guaranteed reliable routing.
        self._exact_patterns = {
            cleaned: (next(iter(tag_set)), exact_priority[cleaned])
            for cleaned, tag_set in exact_map.items()
            if len(tag_set) == 1
        }

    @property
    def pattern_count(self) -> int:
        """Number of example patterns used for matching."""
        return len(self._tags)

    @property
    def tags(self) -> list[str]:
        """Unique intent tags, excluding the fallback intent."""
        return sorted(set(self._tags))

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def predict_intent(self, message: str) -> IntentMatch:
        """Classify ``message`` and return its tag, score and responses."""
        raw_tokens = set(normalize(message, remove_stopwords=False).split())
        cleaned = self._clean(message)
        fallback = IntentMatch(
            "fallback",
            0.0,
            self.responses_by_tag["fallback"],
            reason="empty",
        )
        if not cleaned:
            return fallback

        # Predefined dataset patterns should answer reliably. Only unambiguous
        # normalized exact matches bypass the similarity/guard heuristics.
        exact = self._exact_patterns.get(cleaned)
        if exact:
            exact_tag, exact_priority = exact
            exact_threshold = self.threshold if exact_priority else self.imported_threshold
            if exact_threshold <= 1.0:
                return IntentMatch(
                    exact_tag,
                    1.0,
                    self.responses_by_tag[exact_tag],
                    reason="exact_match",
                )

        try:
            vector = self._vectorizer.transform([cleaned])
        except ValueError:
            return IntentMatch("fallback", 0.0, self.responses_by_tag["fallback"], reason="vectorize_error")

        scores = cosine_similarity(vector, self._pattern_matrix)[0]

        # Imported datasets are noisy. Require a stronger match for them and
        # break exact ties in favour of hand-written JSON intents.
        eligible = [
            index
            for index, score in enumerate(scores)
            if score
            >= (self.threshold if self._priorities[index] else self.imported_threshold)
        ]
        if not eligible:
            return IntentMatch("fallback", 0.0, self.responses_by_tag["fallback"], reason="below_threshold")

        best_index = max(
            eligible,
            key=lambda index: (float(scores[index]), self._priorities[index]),
        )
        confidence = float(scores[best_index])
        tag = self._tags[best_index]
        cleaned_tokens = set(cleaned.split())
        guard_reason = self._quality_guard(raw_tokens, cleaned_tokens, best_index)
        if guard_reason:
            return IntentMatch(
                "fallback",
                confidence,
                self.responses_by_tag["fallback"],
                reason=guard_reason,
            )
        return IntentMatch(tag, confidence, self.responses_by_tag[tag], reason="matched")

    def response_for(self, match: IntentMatch) -> str:
        """Pick a reply from an already-computed match."""
        if self.randomize_responses:
            return random.choice(match.responses)
        return match.responses[0]

    def respond(self, message: str) -> str:
        """Return a response string for ``message``."""
        return self.response_for(self.predict_intent(message))

    def top_matches(self, message: str, limit: int = 3) -> list[tuple[str, float]]:
        """Return the best unique ``(tag, score)`` pairs, for debugging/UI."""
        cleaned = self._clean(message)
        if not cleaned:
            return []
        try:
            vector = self._vectorizer.transform([cleaned])
        except ValueError:
            return []
        scores = cosine_similarity(vector, self._pattern_matrix)[0]

        best_by_tag: dict[str, float] = {}
        for index, score in enumerate(scores):
            tag = self._tags[index]
            if score > best_by_tag.get(tag, -1.0):
                best_by_tag[tag] = float(score)

        ranked = sorted(best_by_tag.items(), key=lambda item: item[1], reverse=True)
        return ranked[:limit]

    def explain(self, message: str) -> str:
        """Human-readable breakdown of how a message was classified."""
        cleaned = self._clean(message)
        match = self.predict_intent(message)
        lines = [
            f"You said:      {message!r}",
            f"Normalized:    {cleaned!r}",
            f"Best intent:   {match.tag} ({match.confidence:.3f})",
            f"Reason:        {match.reason}",
            f"Threshold:     {self.threshold:.3f}",
            "Top matches:   "
            + ", ".join(f"{tag}={score:.3f}" for tag, score in self.top_matches(message)),
        ]
        return "\n".join(lines)


def load_chatbot(**kwargs: Any) -> ChatBot:
    """Convenience factory used by the CLI and API."""
    return ChatBot(**kwargs)
