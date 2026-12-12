"""Intent matching with a selectable backend.

Default backend: TF-IDF + cosine similarity over example patterns (fast baseline).
Optional backend: a fine-tuned transformer intent classifier loaded from a local
model directory (ML showcase path). Both backends return the same IntentMatch
shape so the API/CLI stay unchanged.
"""

from __future__ import annotations

import difflib
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .datasets import DEFAULT_DATASETS, Source, load_intents
from .preprocessing import normalize
from .semantics import synonyms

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
        min_token_overlap: Minimum share of query tokens that must also appear
            in the matched pattern, unless at least two tokens overlap.
        reject_unknown_content: Reject matches whose query contains content
            words missing from the whole vocabulary.
        unknown_coverage_floor: Only apply the unknown-word veto when query
            token coverage against the matched pattern is below this share.
            Lower values keep more valid paraphrases; higher values reject
            more aggressively.
        expand_synonyms: Expand unknown query words with WordNet synonyms that
            already appear in the patterns, so paraphrases are not silently
            dropped by the vectorizer.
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
        unknown_coverage_floor: float = 0.5,
        expand_synonyms: bool = True,
        *,
        intents: list[dict[str, Any]] | None = None,
        model_path: str | Path | None = None,
        model_threshold: float | None = None,
    ) -> None:
        self.intents_path = intents_path
        self.threshold = threshold
        self.imported_threshold = imported_threshold
        self.use_stopwords = use_stopwords
        self.randomize_responses = randomize_responses
        self.min_token_overlap = min_token_overlap
        self.reject_unknown_content = reject_unknown_content
        self.unknown_coverage_floor = unknown_coverage_floor
        self.expand_synonyms = expand_synonyms
        self.model_path = Path(model_path) if model_path else None
        self.model_threshold = (
            float(model_threshold)
            if model_threshold is not None
            else float(os.getenv("INTENT_MODEL_THRESHOLD", "0.45"))
        )
        self.intent_model = None
        self.model_backend = "tfidf"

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
        self._load_intent_model()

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

    def _unknown_tokens(self, cleaned_tokens: set[str]) -> set[str]:
        """Content words the query uses that the patterns never saw.

        ``cleaned_tokens`` already has stopwords removed, so words such as
        "some" or "about" are not mistaken for unknown content. Words with a
        WordNet synonym already present in the vocabulary are not unknown
        either: the synonym expansion lets the matcher score them, so the
        guard should not veto the result afterwards.
        """
        unknown = self._meaningful_tokens(cleaned_tokens) - self._known_tokens
        unknown -= self._QUESTION_WORDS
        if self.expand_synonyms:
            unknown = {
                token
                for token in unknown
                if not (synonyms(token) & self._known_tokens)
            }
        return unknown

    def _query_variants(self, cleaned: str) -> list[str]:
        """Return query variants with unknown words synonym-swapped.

        The vectorizer silently drops out-of-vocabulary words, so keeping the
        original query can let a shorter generic pattern score 1.0. Replacing
        the dropped word instead turns "sea creature shine" into "sea creature
        glow", which is what the bioluminescence patterns actually describe.
        The scorer keeps the best score per pattern across all variants.
        """
        tokens = cleaned.split()
        if not self.expand_synonyms:
            return [cleaned]

        replacements: list[tuple[int, list[str]]] = []
        for index, token in enumerate(tokens):
            if token in self._known_tokens:
                continue
            known = [word for word in synonyms(token) if word in self._known_tokens]
            if known:
                known.sort(key=lambda word: -self._token_frequency.get(word, 0))
                replacements.append((index, known[:4]))

        if not replacements:
            return [cleaned]

        # Do not keep the original query: its unknown word would silently
        # disappear and let a shorter, generic pattern score 1.0 again.
        variants: list[str] = []
        for index, words in replacements:
            for word in words:
                variant = list(tokens)
                variant[index] = word
                variants.append(" ".join(variant))

        if len(replacements) > 1:
            variant = list(tokens)
            for index, words in replacements:
                variant[index] = words[0]
            variants.append(" ".join(variant))

        return variants[:8]

    def _pattern_scores(self, cleaned: str) -> Any:
        """Cosine scores with a guard against generic-pattern collapse.

        Synonym variants replace unknown words, so they do not contain the
        original query's exact bigrams. To keep valid original matches such as
        "middle east" or "turtle risk", the original score is also considered
        when the pattern is at least as long as the query. Short generic
        patterns are excluded: keeping them would let "sea creature shine"
        score 1.0 against the bare "sea creature" pattern again.
        """
        variants = self._query_variants(cleaned)
        if variants == [cleaned]:
            vector = self._vectorizer.transform([cleaned])
            return cosine_similarity(vector, self._pattern_matrix)[0]

        vectors = self._vectorizer.transform([cleaned, *variants])
        scores = cosine_similarity(vectors, self._pattern_matrix)
        merged = scores[1:].max(axis=0)
        query_size = len(cleaned.split())
        for index, pattern_tokens in enumerate(self._pattern_tokens):
            if len(pattern_tokens) >= query_size:
                merged[index] = max(merged[index], scores[0][index])
        return merged

    def _quality_guard(
        self, cleaned_tokens: set[str], pattern_index: int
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

        # Imported datasets are template-like: nouns such as "hotel" or "laptop"
        # are slots, not topic words, so the strict unknown-word veto stays off
        # for them. Their higher similarity threshold is the guard instead.
        if not self._priorities[pattern_index]:
            return None

        meaningful_cleaned = self._meaningful_tokens(cleaned_tokens)
        unknown = self._unknown_tokens(cleaned_tokens)
        missing = meaningful_cleaned - overlap

        if unknown and missing and coverage < self.unknown_coverage_floor:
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
        self._token_frequency: Counter[str] = Counter()
        for tokens in pattern_tokens:
            self._token_frequency.update(tokens)
        # Only unambiguous exact patterns get guaranteed reliable routing.
        self._exact_patterns = {
            cleaned: (next(iter(tag_set)), exact_priority[cleaned])
            for cleaned, tag_set in exact_map.items()
            if len(tag_set) == 1
        }

    def _load_intent_model(self) -> None:
        if not self.model_path:
            return
        try:
            from .intent_model import load_intent_classifier

            model = load_intent_classifier(self.model_path)
        except Exception as exc:  # pragma: no cover - depends on local ML runtime
            print(f"[intent-model] Failed to load {self.model_path}: {exc}")
            return
        if model is None:
            print(f"[intent-model] Model path not found: {self.model_path}")
            return
        missing = [tag for tag in model.labels if tag not in self.responses_by_tag]
        if missing:
            print(f"[intent-model] Ignoring model with unknown labels: {missing[:3]}")
            return
        self.intent_model = model
        self.model_backend = "transformer"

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

        if self.intent_model is not None:
            return self._predict_with_model(cleaned, message)

        try:
            scores = self._pattern_scores(cleaned)
        except ValueError:
            return IntentMatch("fallback", 0.0, self.responses_by_tag["fallback"], reason="vectorize_error")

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
        guard_reason = self._quality_guard(cleaned_tokens, best_index)
        if guard_reason:
            return IntentMatch(
                "fallback",
                confidence,
                self.responses_by_tag["fallback"],
                reason=guard_reason,
            )
        return IntentMatch(tag, confidence, self.responses_by_tag[tag], reason="matched")

    def _predict_with_model(self, cleaned: str, original: str) -> IntentMatch:
        prediction = self.intent_model.predict(original.strip() or cleaned, top_k=5)
        tag = prediction.tag
        confidence = float(prediction.confidence)
        if tag not in self.responses_by_tag or tag == "fallback":
            return IntentMatch("fallback", confidence, self.responses_by_tag["fallback"], reason="model_fallback")
        if confidence < self.model_threshold:
            return IntentMatch("fallback", confidence, self.responses_by_tag["fallback"], reason="below_model_threshold")
        return IntentMatch(tag, confidence, self.responses_by_tag[tag], reason="model")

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
        if self.intent_model is not None:
            prediction = self.intent_model.predict(message.strip() or cleaned, top_k=limit)
            return [(tag, float(score)) for tag, score in prediction.scores[:limit]]
        try:
            scores = self._pattern_scores(cleaned)
        except ValueError:
            return []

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
