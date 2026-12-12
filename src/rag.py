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
SUPPORTED_DOC_EXTS = {".md", ".txt", ".csv", ".pdf"}
CODE_DOC_EXTS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".sql", ".json", ".yml", ".yaml", ".toml", ".md", ".txt",
    ".css", ".scss", ".html", ".sh", ".ps1", ".env.example",
}
SKIP_DIRS = {
    ".git", ".next", ".venv", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", "dist", "build", "coverage", "models", ".turbo",
}
SKIP_FILES = {".env", ".env.local", ".env.development", ".env.production", "web/.env.local"}
MAX_CODE_FILE_BYTES = 200_000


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


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(])", text)
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= 420:
            out.append(part)
        else:
            words = part.split()
            buf: list[str] = []
            n = 0
            for w in words:
                add = len(w) + (1 if buf else 0)
                if buf and n + add > 280:
                    out.append(" ".join(buf))
                    buf = [w]
                    n = len(w)
                else:
                    buf.append(w)
                    n += add
            if buf:
                out.append(" ".join(buf))
    return out


def _chunk_text(text: str, *, max_chars: int = 900, overlap_chars: int = 180) -> list[str]:
    """Paragraph/sentence-aware chunking with overlap for better retrieval."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    blocks = [b.strip() for b in re.split(r"\n\s*\n", cleaned) if b.strip()]
    units: list[str] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        merged: list[str] = []
        for ln in lines:
            # Keep short heading-like lines as standalone context units.
            if len(ln) <= 80 and not re.search(r"[.!?]$", ln):
                merged.append(ln)
            else:
                merged.extend(_split_sentences(ln) or [ln])
        if merged:
            units.extend(merged)

    if not units:
        units = _split_sentences(cleaned) or [cleaned]

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n{unit}".strip() if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(_clean(current))
            tail = current[-overlap_chars:].strip()
            current = f"{tail}\n{unit}".strip() if tail else unit
            if len(current) <= max_chars:
                continue
            chunks.extend(_chunk_text_hard(current, max_chars=max_chars, overlap=overlap_chars))
            current = ""
        else:
            chunks.extend(_chunk_text_hard(unit, max_chars=max_chars, overlap=overlap_chars))
            current = ""

    if current:
        chunks.append(_clean(current))

    deduped: list[str] = []
    for c in chunks:
        c = _clean(c)
        if c and (not deduped or c != deduped[-1]):
            deduped.append(c)
    return deduped


def _chunk_text_hard(text: str, *, max_chars: int = 900, overlap: int = 180) -> list[str]:
    text = _clean(text)
    if not text:
        return []
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return [c for c in out if c]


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


def _pdf_to_text(content: bytes, *, max_pages: int = 200) -> str:
    """Extract text from a PDF. Falls back to OCR for scanned/image pages."""
    try:
        from pypdf import PdfReader
    except Exception as e:  # pragma: no cover - depends on optional install
        raise ValueError(f"PDF support unavailable: install pypdf ({e})") from e

    import io

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as e:
                raise ValueError("PDF is encrypted/password-protected") from e
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not read PDF: {e}") from e

    pages: list[str] = []
    ocr_page_indexes: list[int] = []
    page_count = min(len(reader.pages), max_pages)
    for i in range(page_count):
        try:
            text = reader.pages[i].extract_text() or ""
        except Exception:
            text = ""
        text = _clean(text)
        if text:
            pages.append(text)
        else:
            ocr_page_indexes.append(i)

    # OCR fallback for scanned/image pages (or fully scanned PDFs).
    if ocr_page_indexes:
        ocr_texts = _ocr_pdf_pages(content, page_indexes=ocr_page_indexes, max_pages=max_pages)
        for t in ocr_texts:
            t = _clean(t)
            if t:
                pages.append(t)

    if not pages:
        raise ValueError(
            "No extractable text found in PDF. OCR was attempted but no readable text was detected."
        )
    return "\n\n".join(pages)


def _ocr_pdf_pages(content: bytes, *, page_indexes: list[int], max_pages: int = 200) -> list[str]:
    """OCR selected PDF pages using RapidOCR + pypdfium2 (no system Tesseract required)."""
    if not page_indexes:
        return []
    try:
        import pypdfium2 as pdfium
    except Exception as e:  # pragma: no cover
        raise ValueError(f"Scanned PDF needs OCR, but pypdfium2 is unavailable: {e}") from e
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception as e:  # pragma: no cover
        raise ValueError(f"Scanned PDF needs OCR, but rapidocr-onnxruntime is unavailable: {e}") from e

    try:
        doc = pdfium.PdfDocument(content)
    except Exception as e:
        raise ValueError(f"Could not render PDF for OCR: {e}") from e

    ocr = RapidOCR()
    texts: list[str] = []
    for i in page_indexes:
        if i >= len(doc) or i >= max_pages:
            continue
        try:
            page = doc[i]
            # 2x scale improves OCR on small text.
            bitmap = page.render(scale=2.0)
            img = bitmap.to_pil().convert("RGB")
            result, _ = ocr(np.array(img))
            if result:
                page_text = "\n".join(str(item[1]).strip() for item in result if len(item) > 1 and str(item[1]).strip())
            else:
                page_text = ""
            if page_text.strip():
                texts.append(page_text.strip())
        except Exception:
            # Skip unreadable pages; continue OCR on remaining pages.
            continue
        finally:
            try:
                page.close()
            except Exception:
                pass
    try:
        doc.close()
    except Exception:
        pass
    return texts


def load_knowledge_chunks(knowledge_dir: str | Path) -> list[RagChunk]:
    root = Path(knowledge_dir)
    if not root.exists() or not root.is_dir():
        return []
    chunks: list[RagChunk] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_DOC_EXTS:
            continue
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                raw_bytes = path.read_bytes()
                text = _pdf_to_text(raw_bytes)
            else:
                text = path.read_text(encoding="utf-8", errors="ignore")
                if ext == ".csv":
                    text = _csv_to_text(text)
        except Exception as e:
            logger.warning("RAG: failed to read %s: %s", path, e)
            continue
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




def _is_probably_secret_path(path: Path) -> bool:
    name = path.name.lower()
    if name in {".env", ".env.local", ".env.development", ".env.production"}:
        return True
    if name.startswith(".env.") and not name.endswith(".example"):
        return True
    return False


def load_codebase_chunks(root: str | Path, *, max_files: int = 400) -> list[RagChunk]:
    "Index source files from the repo so the bot can explain this codebase." 
    base = Path(root)
    if not base.exists() or not base.is_dir():
        return []
    chunks: list[RagChunk] = []
    count = 0
    for path in sorted(base.rglob("*")):
        if count >= max_files:
            logger.warning("RAG codebase indexing capped at %s files", max_files)
            break
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if _is_probably_secret_path(path) or rel in SKIP_FILES:
            continue
        suffix = path.suffix.lower()
        allowed_name = path.name in {"Dockerfile", "Makefile", "README"}
        if suffix not in CODE_DOC_EXTS and not allowed_name:
            continue
        try:
            if path.stat().st_size > MAX_CODE_FILE_BYTES:
                continue
            raw = path.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="ignore")
        except Exception as e:
            logger.warning("RAG: failed to read code file %s: %s", path, e)
            continue
        text = text.strip()
        if not text:
            continue
        prefix = f"File: {rel}\n"
        for i, chunk in enumerate(_chunk_text(prefix + text, max_chars=1200, overlap_chars=150)):
            chunks.append(
                RagChunk(
                    chunk_id=f"code:{rel}:{i}",
                    source=rel,
                    text=chunk,
                    kind="code",
                    tag=None,
                )
            )
        count += 1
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
        codebase_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.knowledge_dir = Path(knowledge_dir)
        self.top_k = top_k
        self.min_score = min_score
        self.enabled = enabled
        self.codebase_dir = Path(codebase_dir) if codebase_dir else None
        self._model: Any = None
        self._chunks: list[RagChunk] = []
        self._embeddings: np.ndarray | None = None
        self.last_error: str | None = None

    @classmethod
    def from_env(cls, *, knowledge_dir: str | Path | None = None) -> "RagIndex":
        root = Path(__file__).resolve().parent.parent
        kd = knowledge_dir or os.getenv("RAG_KNOWLEDGE_DIR", str(root / "knowledge"))
        codebase = os.getenv("RAG_CODEBASE_DIR", "").strip()
        # Default off: do not expose/index this project's codebase unless explicitly enabled.
        codebase_dir = codebase or (str(root) if _env_bool("RAG_INDEX_CODEBASE", False) else None)
        return cls(
            model_name=os.getenv("RAG_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            knowledge_dir=kd,
            top_k=_env_int("RAG_TOP_K", 3),
            min_score=float(os.getenv("RAG_MIN_SCORE", "0.25") or 0.25),
            enabled=_env_bool("RAG_ENABLED", True),
            codebase_dir=codebase_dir,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ready": self._embeddings is not None,
            "model": self.model_name,
            "knowledge_dir": str(self.knowledge_dir),
            "codebase_dir": str(self.codebase_dir) if self.codebase_dir else None,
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
        if self.codebase_dir:
            code_chunks = load_codebase_chunks(self.codebase_dir)
            chunks.extend(code_chunks)
            if code_chunks:
                logger.info("RAG codebase indexed: %s chunks from %s", len(code_chunks), self.codebase_dir)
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

    @staticmethod
    def _lexical_score(query: str, text: str) -> float:
        q_tokens = {t for t in re.findall(r"[a-z0-9_]+", query.lower()) if len(t) > 2}
        if not q_tokens:
            return 0.0
        text_tokens = set(re.findall(r"[a-z0-9_]+", text.lower()))
        hits = 0
        for t in q_tokens:
            forms = {t}
            if t.endswith("s") and len(t) > 3:
                forms.add(t[:-1])
            else:
                forms.add(f"{t}s")
            if forms & text_tokens:
                hits += 1
        return hits / len(q_tokens)

    @staticmethod
    def _intent_for_query(query: str) -> str:
        q = (query or "").lower()
        code_signals = (
            "codebase", "code base", "how does this", "how this works", "explain this project",
            "api.py", "src/", "web/", "function", "class ", "endpoint", "bug", "refactor",
            "implement", "where is", "which file", "file ", "stack trace", "traceback",
            "typescript", "python", "next.js", "fastapi", "supabase", "rag", "llm", "sql",
        )
        return "code" if any(s in q for s in code_signals) else "general"

    def search(self, query: str, *, top_k: int | None = None, prefer_code: bool | None = None) -> list[RagHit]:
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

        semantic = np.dot(self._embeddings, np.asarray(q_emb[0], dtype=np.float32))
        if semantic.size == 0:
            return []

        # Blend semantic similarity with lightweight lexical overlap.
        # This helps exact SQL terms/identifiers where embeddings can be fuzzy.
        code_intent = self._intent_for_query(q) == "code" if prefer_code is None else prefer_code
        candidate_n = min(len(self._chunks), max(k * 10, 30))
        idxs = np.argsort(-semantic)[:candidate_n].tolist()
        scored: list[tuple[float, float, int]] = []
        q_lower = q.lower()
        for idx in idxs:
            sem = float(semantic[idx])
            chunk = self._chunks[idx]
            lex = self._lexical_score(q_lower, chunk.text + " " + (chunk.tag or "") + " " + chunk.source)
            # Small boost when query mentions the source filename.
            src_boost = 0.08 if chunk.source.lower() in q_lower else 0.0
            # Slight preference for uploaded docs over generic intent snippets for doc-like questions.
            doc_boost = 0.03 if chunk.kind == "doc" else 0.0
            kind_boost = 0.0
            if code_intent:
                if chunk.kind == "code":
                    kind_boost += 0.12
                elif chunk.kind == "doc":
                    kind_boost += 0.02
            elif chunk.kind == "intent":
                kind_boost += 0.02
            final = (0.80 * sem) + (0.20 * lex) + src_boost + doc_boost + kind_boost
            scored.append((final, sem, idx))

        scored.sort(key=lambda t: (-t[0], -t[1]))
        hits: list[RagHit] = []
        seen_text: set[str] = set()
        for final, sem, idx in scored:
            if sem < self.min_score and final < self.min_score:
                continue
            chunk = self._chunks[idx]
            norm = _clean(chunk.text.lower())[:220]
            if norm in seen_text:
                continue
            seen_text.add(norm)
            hits.append(RagHit(chunk=chunk, score=round(final, 4)))
            if len(hits) >= k:
                break
        return hits

    @staticmethod
    def rerank_hits(query: str, hits: Iterable[RagHit], *, top_k: int = 3) -> list[RagHit]:
        """Re-rank vector hits with lexical overlap and light source/document boosts."""
        q = _clean(query).lower()
        scored: list[tuple[float, float, RagHit]] = []
        for hit in hits:
            chunk = hit.chunk
            base = float(hit.score)
            lex = RagIndex._lexical_score(q, f"{chunk.text} {chunk.tag or ''} {chunk.source}")
            src_boost = 0.08 if chunk.source.lower() in q else 0.0
            doc_boost = 0.03 if chunk.kind == "doc" else 0.0
            final = (0.82 * base) + (0.18 * lex) + src_boost + doc_boost
            scored.append((final, base, hit))
        scored.sort(key=lambda t: (-t[0], -t[1]))

        out: list[RagHit] = []
        seen: set[str] = set()
        for final, base, hit in scored:
            key = _clean(hit.chunk.text.lower())[:220]
            if key in seen:
                continue
            seen.add(key)
            out.append(RagHit(chunk=hit.chunk, score=round(final, 4)))
            if len(out) >= max(1, top_k):
                break
        return out

    @staticmethod
    def format_hits(hits: Iterable[RagHit], *, max_chars: int = 3200) -> str:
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
