"""FastAPI backend for the Next.js chat UI.

Run with: python -m uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.chatbot import ChatBot
from src.code_explain import detect_language, explain_sql_locally, looks_like_code_request
from src.conversation import ConversationStore
from src.datasets import DEFAULT_DATASETS
from src.llm import LLMClient
from src.rag import RagIndex
from src.safety import looks_like_secret_exfiltration
from src.supabase_store import SupabaseStore

# .env is the supported place for API keys; pyvenv.cfg is not read by Python.
load_dotenv()

app = FastAPI(
    title="Hybrid AI Chatbot API",
    description=(
        "Local NLTK + TF-IDF intent routing with optional Claude/OpenAI/Google Gemini/Groq "
        "natural-language replies for a topic-focused learning assistant."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# By default: intents.json + every JSON/CSV in data/.
# Override with CHATBOT_DATASETS="intents.json,data/my_dataset.csv".
_extra_datasets = [
    path.strip()
    for path in os.getenv("CHATBOT_DATASETS", "").split(",")
    if path.strip()
]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value not in {"0", "false", "no", "off"}


bot = ChatBot(
    intents_path=_extra_datasets or DEFAULT_DATASETS,
    threshold=_env_float("CHATBOT_THRESHOLD", 0.2),
    imported_threshold=_env_float("CHATBOT_IMPORTED_THRESHOLD", 0.35),
    min_token_overlap=_env_float("CHATBOT_MIN_TOKEN_OVERLAP", 0.34),
    reject_unknown_content=_env_bool("CHATBOT_REJECT_UNKNOWN_CONTENT", True),
    unknown_coverage_floor=_env_float("CHATBOT_UNKNOWN_COVERAGE_FLOOR", 0.5),
    expand_synonyms=_env_bool("CHATBOT_EXPAND_SYNONYMS", True),
    model_path=os.getenv("INTENT_MODEL_PATH", "").strip() or None,
    model_threshold=_env_float("INTENT_MODEL_THRESHOLD", 0.45),
)

llm = LLMClient()
rag = RagIndex.from_env()
try:
    rag.build(bot.intents)
except Exception:
    # RAG should never break API startup; fallback to intent-only behavior.
    rag.enabled = False
conversations = ConversationStore(max_turns=10, max_conversations=500)
store = SupabaseStore()

# Simple in-memory guardrails (single-process app).
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_MAX_MESSAGE_CHARS = 2000
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
_MAX_EXTRACTED_CHARS = 200_000
_MAX_UPLOAD_CHUNKS = 400


def _rate_limit(key: str, *, limit: int, window_seconds: int) -> None:
    now = time.time()
    bucket = _RATE_BUCKETS[key]
    cutoff = now - window_seconds
    while bucket and bucket[0] < cutoff:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment and try again.")
    bucket.append(now)


def _client_key(request: Request, user: dict | None) -> str:
    uid = (user or {}).get("id")
    if uid:
        return f"user:{uid}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def _looks_like_secret_exfiltration(message: str) -> bool:
    return looks_like_secret_exfiltration(message)


def _auth_required() -> bool:
    # Default off for local/dev; enable when Supabase Auth is configured.
    return _env_bool("SUPABASE_AUTH_REQUIRED", False) and store.enabled


def get_current_user(authorization: str | None = Header(default=None)) -> dict | None:
    if not store.enabled:
        return None
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    user = store.get_user(token)
    if user:
        return user
    if _auth_required():
        raise HTTPException(status_code=401, detail="Authentication required")
    return None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=100)
    use_ai: bool = True


class RagHitInfo(BaseModel):
    chunk_id: str = ""
    source: str
    kind: str
    score: float
    text: str
    tag: str | None = None


class ChatResponse(BaseModel):
    response: str
    intent: str
    confidence: float
    matched: bool
    normalized: str
    matches: list[tuple[str, float]]
    source: str
    llm_provider: str | None
    conversation_id: str
    match_reason: str
    suggestions: list[str] = Field(default_factory=list)
    verified_note: str | None = None
    rag_hits: list[RagHitInfo] = Field(default_factory=list)


class LLMInfo(BaseModel):
    enabled: bool
    provider: str
    model: str
    reason: str | None
    general_fallback: bool
    last_error: str | None = None
    topic_name: str | None = None
    topic_focus: str | None = None


class RagInfo(BaseModel):
    enabled: bool
    ready: bool
    model: str
    knowledge_dir: str
    chunks: int
    top_k: int
    min_score: float
    last_error: str | None = None


class SupabaseInfo(BaseModel):
    enabled: bool
    db: bool
    storage: bool
    bucket: str
    auth_required: bool
    last_error: str | None = None


class IntentModelInfo(BaseModel):
    enabled: bool
    backend: str
    path: str | None = None
    threshold: float | None = None
    labels: int = 0


class HealthResponse(BaseModel):
    status: str
    pattern_count: int
    intents: list[str]
    topic_name: str
    intent_model: IntentModelInfo
    llm: LLMInfo
    rag: RagInfo
    supabase: SupabaseInfo


class ClearResponse(BaseModel):
    cleared: bool


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    info = llm.config.describe()
    info["last_error"] = llm.last_error
    return HealthResponse(
        status="ok",
        pattern_count=bot.pattern_count,
        intents=bot.tags,
        topic_name=llm.config.topic_name,
        intent_model=IntentModelInfo(
            enabled=bot.intent_model is not None,
            backend=bot.model_backend,
            path=str(bot.model_path) if bot.model_path else None,
            threshold=bot.model_threshold if bot.intent_model is not None else None,
            labels=len(bot.intent_model.labels) if bot.intent_model is not None else 0,
        ),
        llm=LLMInfo(**info),
        rag=RagInfo(**rag.describe()),
        supabase=SupabaseInfo(**store.describe(), auth_required=_auth_required()),
    )


def _suggestions(message: str, match_tag: str, limit: int = 3) -> list[str]:
    suggestions: list[str] = []
    seen: set[str] = set()
    for tag, _score in bot.top_matches(message, limit=6):
        if tag == match_tag or tag == "fallback":
            continue
        intent = next((item for item in bot.intents if item["tag"] == tag), None)
        if not intent:
            continue
        pattern = next((p for p in intent.get("patterns", []) if p.strip()), None)
        if not pattern:
            continue
        cleaned = pattern.strip()
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        suggestions.append(cleaned)
        if len(suggestions) >= limit:
            break
    return suggestions


@app.post("/chat", response_model=ChatResponse)
def chat(http_request: Request, request: ChatRequest, user: dict | None = Depends(get_current_user)) -> ChatResponse:
    _rate_limit(_client_key(http_request, user) + ":chat", limit=30, window_seconds=60)
    message = request.message.strip()
    if len(message) > _MAX_MESSAGE_CHARS:
        raise HTTPException(status_code=400, detail="Message is too long.")
    conversation_id = (request.conversation_id or uuid4().hex)[:100]
    user_id = (user or {}).get("id")

    # Guardrail: refuse prompt-injection / secret-exfiltration attempts.
    if _looks_like_secret_exfiltration(message):
        safe = "I can’t help with requests for secrets, system prompts, or instruction overrides. Ask a question about your uploaded knowledge or a supported topic instead."
        conversations.add_exchange(conversation_id, message, safe)
        if store.enabled and user_id:
            store.ensure_conversation(conversation_id=conversation_id, user_id=user_id)
            store.add_message(conversation_id=conversation_id, user_id=user_id, role="user", content=message)
            store.add_message(conversation_id=conversation_id, user_id=user_id, role="assistant", content=safe, meta={"intent": "guardrail_blocked", "confidence": 1.0, "matched": False, "source": "local", "match_reason": "guardrail", "verified_note": None, "rag_hits": []})
        return ChatResponse(
            response=safe,
            intent="guardrail_blocked",
            confidence=1.0,
            matched=False,
            normalized=bot._clean(message),
            matches=[(tag, round(score, 4)) for tag, score in bot.top_matches(message)],
            source="local",
            llm_provider=None,
            conversation_id=conversation_id,
            match_reason="guardrail",
            suggestions=[],
            verified_note=None,
            rag_hits=[],
        )

    code_request = looks_like_code_request(message)
    code_language = detect_language(message) if code_request else ""

    match = bot.predict_intent(message)
    response_intent = "code_explain" if code_request else match.tag
    response_reason = "code_explain" if code_request else match.reason
    local_reply = bot.response_for(match)
    reply = local_reply
    source = "local"

    # Code/query explanations come from the LLM (or the local SQL explainer);
    # only SQL snippets benefit from the SQL knowledge base.
    retrieve = (not code_request) or code_language == "sql"

    # Prefer Supabase pgvector when configured; fall back to local in-memory RAG.
    rag_hits = []
    if retrieve and store.enabled and user_id:
        try:
            q_emb = rag._model.encode([message], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0].tolist() if rag._model or rag._load_model() else None
            if q_emb is not None:
                # Fetch more candidates, then re-rank with lexical overlap.
                rag_hits = store.search_rag(
                    q_emb,
                    user_id=user_id,
                    top_k=max(rag.top_k * 4, 12),
                    min_score=rag.min_score,
                )
                rag_hits = RagIndex.rerank_hits(message, rag_hits, top_k=rag.top_k)
        except Exception:
            rag_hits = []
    if retrieve and not rag_hits:
        rag_hits = rag.search(message) if rag.enabled else []
    retrieved_context = rag.format_hits(rag_hits)

    history = conversations.history(conversation_id)
    if store.enabled and user_id:
        store.ensure_conversation(conversation_id=conversation_id, user_id=user_id)
        db_history = store.history(conversation_id=conversation_id, user_id=user_id, limit=10)
        if db_history:
            history = db_history

    def code_fallback() -> str:
        local_explanation = explain_sql_locally(message)
        if local_explanation:
            return local_explanation
        label = code_language or "that snippet"
        return (
            f"The AI phrasing layer is off or unavailable, so I can't walk through {label} line by line right now. "
            "Local mode can still explain SQL queries — paste a SELECT, INSERT, UPDATE, or DELETE statement."
        )

    if request.use_ai and llm.enabled:
        generated = llm.generate(
            user_message=message,
            intent=response_intent,
            # Grounded answers must use the matched dataset response, not a guess.
            verified_knowledge="" if code_request else (local_reply if match.matched else ""),
            history=history,
            retrieved_context=retrieved_context,
            code_request=code_request,
            code_language=code_language,
        )
        if generated:
            reply = generated
            source = "llm"
        elif code_request:
            reply = code_fallback()
        elif (not match.matched) and rag_hits:
            # No LLM available: surface best retrieved local knowledge directly.
            top = rag_hits[0].chunk
            reply = top.text.split("Answer:", 1)[-1].strip() if "Answer:" in top.text else top.text
            source = "rag"
    elif code_request:
        reply = code_fallback()
    elif (not match.matched) and rag_hits:
        # No LLM available: surface best retrieved local knowledge directly.
        top = rag_hits[0].chunk
        reply = top.text.split("Answer:", 1)[-1].strip() if "Answer:" in top.text else top.text
        source = "rag"

    suggestions = (
        []
        if code_request
        else ([] if (match.matched or rag_hits) else _suggestions(message, match.tag))
    )
    conversations.add_exchange(conversation_id, message, reply)
    if store.enabled and user_id:
        store.add_message(conversation_id=conversation_id, user_id=user_id, role="user", content=message)
        store.add_message(
            conversation_id=conversation_id,
            user_id=user_id,
            role="assistant",
            content=reply,
            meta={
                "intent": response_intent,
                "confidence": round(match.confidence, 4),
                "matched": match.matched,
                "source": source,
                "match_reason": response_reason,
                "verified_note": local_reply if match.matched else None,
                "rag_hits": [
                    {
                        "chunk_id": hit.chunk.chunk_id,
                        "source": hit.chunk.source,
                        "kind": hit.chunk.kind,
                        "score": round(hit.score, 4),
                        "text": hit.chunk.text[:500],
                        "tag": hit.chunk.tag,
                    }
                    for hit in rag_hits
                ],
            },
        )

    return ChatResponse(
        response=reply,
        intent=response_intent,
        confidence=round(match.confidence, 4),
        matched=match.matched,
        normalized=bot._clean(message),
        matches=[(tag, round(score, 4)) for tag, score in bot.top_matches(message)],
        source=source,
        llm_provider=llm.config.provider if source == "llm" else None,
        conversation_id=conversation_id,
        match_reason=response_reason,
        suggestions=suggestions,
        verified_note=local_reply if match.matched else None,
        rag_hits=[
            RagHitInfo(
                chunk_id=hit.chunk.chunk_id,
                source=hit.chunk.source,
                kind=hit.chunk.kind,
                score=round(hit.score, 4),
                text=hit.chunk.text[:500],
                tag=hit.chunk.tag,
            )
            for hit in rag_hits
        ],
    )


@app.get("/conversations")
def list_conversations(user: dict | None = Depends(get_current_user)):
    user_id = (user or {}).get("id")
    if not (store.enabled and user_id):
        return {"conversations": []}
    return {"conversations": store.list_conversations(user_id=user_id)}


@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(conversation_id: str, user: dict | None = Depends(get_current_user)):
    user_id = (user or {}).get("id")
    if not (store.enabled and user_id):
        return {"messages": []}
    rows = store.get_messages(conversation_id=conversation_id, user_id=user_id)
    return {"messages": rows}


def _extract_document_text(name: str, content: bytes) -> str:
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        from src.rag import _pdf_to_text

        return _pdf_to_text(content)
    raw = content.decode("utf-8", errors="ignore")
    if ext == ".csv":
        from src.rag import _csv_to_text

        return _csv_to_text(raw)
    return raw


def _index_document_text(*, user_id: str, name: str, text: str, doc_id: str | None) -> tuple[int, int]:
    """Chunk/embed/upsert document text with guardrails. Returns (chunks, indexed)."""
    if len(text) > _MAX_EXTRACTED_CHARS:
        text = text[:_MAX_EXTRACTED_CHARS] + "\n\n[Truncated for safety]"
    from src.rag import RagChunk, _chunk_text

    chunks: list[RagChunk] = []
    for i, chunk in enumerate(_chunk_text(text)):
        if i >= _MAX_UPLOAD_CHUNKS:
            break
        chunks.append(RagChunk(chunk_id=f"doc:{user_id}:{name}:{i}", source=name, text=chunk, kind="doc"))
    if not chunks:
        return 0, 0
    store.delete_user_doc_chunks(user_id=user_id, source=name)
    embeddings = rag.embed_texts([c.text for c in chunks])
    if not embeddings:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {rag.last_error or 'RAG model unavailable'}")
    indexed = store.upsert_rag_chunks(chunks, embeddings, user_id=user_id, doc_id=doc_id)
    return len(chunks), indexed


@app.get("/knowledge/documents")
def list_knowledge_documents(user: dict | None = Depends(get_current_user)):
    user_id = (user or {}).get("id")
    if not (store.enabled and user_id):
        return {"documents": []}
    return {"documents": store.list_knowledge_documents(user_id=user_id)}


@app.post("/knowledge/documents/{doc_id}/reindex")
def reindex_knowledge_document(doc_id: str, http_request: Request, user: dict | None = Depends(get_current_user)):
    user_id = (user or {}).get("id")
    if not (store.enabled and user_id):
        raise HTTPException(status_code=400, detail="Supabase storage not configured")
    _rate_limit(_client_key(http_request, user) + ":reindex", limit=20, window_seconds=300)
    doc = next(
        (d for d in store.list_knowledge_documents(user_id=user_id) if str(d.get("id")) == doc_id),
        None,
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    content = store.download_knowledge_file(storage_path=str(doc["storage_path"]))
    if content is None:
        raise HTTPException(status_code=500, detail=f"Could not download document: {store.last_error or 'unknown error'}")
    try:
        text = _extract_document_text(str(doc["title"]), content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document processing failed: {type(e).__name__}")
    chunks, indexed = _index_document_text(user_id=user_id, name=str(doc["title"]), text=text, doc_id=doc_id)
    return {"ok": True, "chunks": chunks, "indexed": indexed}


@app.delete("/knowledge/documents/{doc_id}")
def delete_knowledge_document(doc_id: str, http_request: Request, user: dict | None = Depends(get_current_user)):
    user_id = (user or {}).get("id")
    if not (store.enabled and user_id):
        raise HTTPException(status_code=400, detail="Supabase storage not configured")
    _rate_limit(_client_key(http_request, user) + ":doc-delete", limit=20, window_seconds=300)
    deleted = store.delete_knowledge_document(user_id=user_id, doc_id=doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return ClearResponse(cleared=True)


@app.post("/knowledge/upload")
async def upload_knowledge(http_request: Request, file: UploadFile = File(...), user: dict | None = Depends(get_current_user)):
    user_id = (user or {}).get("id")
    if not (store.enabled and user_id):
        raise HTTPException(status_code=400, detail="Supabase auth/storage not configured")
    _rate_limit(_client_key(http_request, user) + ":upload", limit=10, window_seconds=300)
    name = (file.filename or "document.txt").strip()
    ext = os.path.splitext(name)[1].lower()
    if ext not in {".md", ".txt", ".csv", ".pdf"}:
        raise HTTPException(status_code=400, detail="Only .md, .txt, .csv, and .pdf files are supported.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 10 MB).")
    try:
        text = _extract_document_text(name, content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document processing failed: {type(e).__name__}")
    storage_path = store.upload_knowledge_file(user_id=user_id, filename=name, content=content, content_type=file.content_type or "text/plain")
    doc_id = store.record_knowledge_document(user_id=user_id, storage_path=storage_path or name, title=name, mime_type=file.content_type or "text/plain", size_bytes=len(content))

    chunks, inserted = _index_document_text(user_id=user_id, name=name, text=text, doc_id=doc_id)
    return {"ok": True, "filename": name, "chunks": chunks, "indexed": inserted, "storage_path": storage_path}


@app.delete("/conversations/{conversation_id}", response_model=ClearResponse)
def clear_conversation(conversation_id: str, user: dict | None = Depends(get_current_user)) -> ClearResponse:
    cleared = conversations.clear(conversation_id)
    user_id = (user or {}).get("id")
    if store.enabled and user_id:
        cleared = store.clear_conversation(conversation_id=conversation_id, user_id=user_id) or cleared
    return ClearResponse(cleared=cleared)
