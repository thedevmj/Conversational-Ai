"""Lightweight local RAG over intent knowledge and external docs.

Indexes intent responses/tags and text/markdown files in a knowledge folder
using sentence-transformer embeddings. Retrieval returns top matching chunks
that can be passed to the LLM as grounded context.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_DOC_EXTS = {".md", ".txt"}


@dataclass(frozen=True)
class RagChunk:
    chunk_id: str
    source: str
    text: str
    kind: str  # intent|doc
    tag: str | None = None


@dataclass(frozen=True)
class RagHit:
    chunk: RagChunk
    score: float


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip())
    except ValueError:
        return default


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _chunk_text(text: str, *, max_chars: int = 700, overlap: int = 120) -> list[str]:
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                chunks.append(para[start:end].strip())
                if end >= len(para):
                    break
                start = max(0, end - overlap)
            continue
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = para
    if current:
        chunks.append(current.strip())
    return [_clean(c) for c in chunks if _clean(c)]


def _csv_to_text(text: str, *, max_rows: int = 2000) -> str:
    import csv, io
    try:
        reader = csv.DictReader(io.StringIO(text))
        fieldnames = [f.strip() for f in (reader.fieldnames or []) if f and f.strip()]
    except Exception:
        return text
    if not fieldnames:
        return text
    lower = {f.lower(): f for f in fieldnames}
    # Intent-style CSVs become readable Q/A knowledge.
    tag = lower.get("tag") or lower.get("intent") or lower.get("label")
    pattern = lower.get("pattern") or lower.get("text") or lower.get("utterance") or lower.get("question")
    response = lower.get("response") or lower.get("answer") or lower.get("reply")
    lines: list[str] = []
    for i, row in enumerate(reader):
        if i >= max_rows:
            lines.append(f"... truncated after {max_rows} rows ...")
            break
        if pattern and response:
            q = str(row.get(pattern, "") or "").strip()
            a = str(row.get(response, "") or "").strip()
            t = str(row.get(tag, "") or "").strip() if tag else ""
            if not (q or a):
                continue
            prefix = f"[{t}] " if t else ""
            lines.append(f"{prefix}Q: {q}\nA: {a}" if q or a else "")
        else:
            parts = []
            for f in fieldnames[:12]:
                v = str(row.get(f, "") or "").strip()
                if v:
                    parts.append(f"{f}: {v}")
            if parts:
                lines.append("- " + "; ".join(parts))
    return "\n".join(lines).strip() or text


def load_knowledge_chunks(knowledge_dir: str | Path) -> list[RagChunk]:
    root = Path(knowledge_dir)
    if not root.exists() or not root.is_dir():
        return []
    chunks: list[RagChunk] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_DOC_EXTS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            logger.warning("RAG: failed to read %s", path)
            continue
        if path.suffix.lower() == ".csv":
            text = _csv_to_text(text)
        rel = str(path.relative_to(root))
        for i, chunk in enumerate(_chunk_text(text)):
            chunks.append(
                RagChunk(
                    chunk_id=f"doc:{rel}:{i}",
                    source=rel,
                    text=chunk,
                    kind="doc",
                )
            )
    return chunks


def load_intent_chunks(intents: Iterable[dict[str, Any]]) -> list[RagChunk]:
    chunks: list[RagChunk] = []
    for intent in intents:
        tag = str(intent.get("tag", "")).strip()
        if not tag or tag == "fallback":
            continue
        patterns = [str(p).strip() for p in intent.get("patterns", []) if str(p).strip()]
        responses = [str(r).strip() for r in intent.get("responses", []) if str(r).strip()]
        for i, response in enumerate(responses):
            # Include a few patterns as semantic cues; keep response as authoritative text.
            cue_patterns = patterns[:8]
            cue = f"Example questions: {' | '.join(cue_patterns)}\n" if cue_patterns else ""
            text = _clean(f"Topic: {tag}\n{cue}Answer: {response}")
            if not text:
                continue
            chunks.append(
                RagChunk(
                    chunk_id=f"intent:{tag}:{i}",
                    source=f"intent:{tag}",
                    text=text,
                    kind="intent",
                    tag=tag,
                )
            )
    return chunks


class RagIndex:
    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        knowledge_dir: str | Path = "knowledge",
        top_k: int = 3,
        min_score: float = 0.25,
        enabled: bool = True,
    ) -> None:
        self.model_name = model_name
        self.knowledge_dir = Path(knowledge_dir)
        self.top_k = top_k
        self.min_score = min_score
        self.enabled = enabled
        self._model: Any = None
        self._chunks: list[RagChunk] = []
        self._embeddings: np.ndarray | None = None
        self.last_error: str | None = None

    @classmethod
    def from_env(cls, *, knowledge_dir: str | Path | None = None) -> "RagIndex":
        root = Path(__file__).resolve().parent.parent
        kd = knowledge_dir or os.getenv("RAG_KNOWLEDGE_DIR", str(root / "knowledge"))
        return cls(
            model_name=os.getenv("RAG_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            knowledge_dir=kd,
            top_k=_env_int("RAG_TOP_K", 3),
            min_score=float(os.getenv("RAG_MIN_SCORE", "0.25") or 0.25),
            enabled=_env_bool("RAG_ENABLED", True),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ready": self._embeddings is not None,
            "model": self.model_name,
            "knowledge_dir": str(self.knowledge_dir),
            "chunks": len(self._chunks),
            "top_k": self.top_k,
            "min_score": self.min_score,
            "last_error": self.last_error,
        }

    @property
    def chunks(self) -> list[RagChunk]:
        return list(self._chunks)

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:  # pragma: no cover - depends on optional install
            self.last_error = f"sentence-transformers unavailable: {e}"
            logger.warning("RAG disabled: %s", self.last_error)
            self.enabled = False
            return None
        try:
            self._model = SentenceTransformer(self.model_name)
            self.last_error = None
        except Exception as e:  # pragma: no cover
            self.last_error = f"failed to load RAG model: {e}"
            logger.warning("RAG disabled: %s", self.last_error)
            self.enabled = False
            self._model = None
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = self._load_model()
        if model is None:
            return []
        vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32).tolist()

    def build(self, intents: Iterable[dict[str, Any]]) -> None:
        self._chunks = []
        self._embeddings = None
        if not self.enabled:
            return
        model = self._load_model()
        if model is None:
            return

        chunks = [*load_intent_chunks(intents), *load_knowledge_chunks(self.knowledge_dir)]
        if not chunks:
            self._chunks = []
            self._embeddings = None
            self.last_error = None
            return

        texts = [c.text for c in chunks]
        try:
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as e:  # pragma: no cover
            self.last_error = f"failed to embed RAG chunks: {e}"
            logger.warning("%s", self.last_error)
            self.enabled = False
            return

        self._chunks = chunks
        self._embeddings = np.asarray(embeddings, dtype=np.float32)
        self.last_error = None
        logger.info("RAG index built: %s chunks", len(self._chunks))

    def search(self, query: str, *, top_k: int | None = None) -> list[RagHit]:
        if not self.enabled or self._embeddings is None or not self._chunks:
            return []
        q = _clean(query)
        if not q:
            return []
        model = self._load_model()
        if model is None:
            return []
        k = max(1, top_k or self.top_k)
        try:
            q_emb = model.encode(
                [q],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as e:  # pragma: no cover
            self.last_error = f"RAG query failed: {e}"
            return []
        scores = np.dot(self._embeddings, np.asarray(q_emb[0], dtype=np.float32))
        if scores.size == 0:
            return []
        idxs = np.argsort(-scores)[:k]
        hits: list[RagHit] = []
        for idx in idxs.tolist():
            score = float(scores[idx])
            if score < self.min_score:
                continue
            hits.append(RagHit(chunk=self._chunks[idx], score=score))
        return hits

    @staticmethod
    def format_hits(hits: Iterable[RagHit], *, max_chars: int = 1800) -> str:
        parts: list[str] = []
        total = 0
        for i, hit in enumerate(hits, start=1):
            label = hit.chunk.tag or hit.chunk.source
            block = f"[{i}] ({hit.chunk.kind}:{label}, score={hit.score:.3f})\n{hit.chunk.text}".strip()
            if total + len(block) > max_chars and parts:
                break
            parts.append(block)
            total += len(block)
        return "\n\n".join(parts)
