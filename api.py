"""FastAPI backend for the Next.js chat UI.

Run with: python -m uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import os
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.chatbot import ChatBot
from src.conversation import ConversationStore
from src.datasets import DEFAULT_DATASETS
from src.llm import LLMClient
from src.rag import RagIndex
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
    message: str = Field(min_length=1, max_length=1000)
    conversation_id: str | None = Field(default=None, max_length=100)
    use_ai: bool = True


class RagHitInfo(BaseModel):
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
def chat(request: ChatRequest, user: dict | None = Depends(get_current_user)) -> ChatResponse:
    message = request.message.strip()
    conversation_id = request.conversation_id or uuid4().hex
    user_id = (user or {}).get("id")

    match = bot.predict_intent(message)
    local_reply = bot.response_for(match)
    reply = local_reply
    source = "local"

    # Prefer Supabase pgvector when configured; fall back to local in-memory RAG.
    rag_hits = []
    if store.enabled and user_id:
        try:
            q_emb = rag._model.encode([message], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0].tolist() if rag._model or rag._load_model() else None
            if q_emb is not None:
                rag_hits = store.search_rag(q_emb, user_id=user_id, top_k=rag.top_k, min_score=rag.min_score)
        except Exception:
            rag_hits = []
    if not rag_hits:
        rag_hits = rag.search(message) if rag.enabled else []
    retrieved_context = rag.format_hits(rag_hits)

    history = conversations.history(conversation_id)
    if store.enabled and user_id:
        store.ensure_conversation(conversation_id=conversation_id, user_id=user_id)
        db_history = store.history(conversation_id=conversation_id, user_id=user_id, limit=10)
        if db_history:
            history = db_history

    if request.use_ai and llm.enabled:
        generated = llm.generate(
            user_message=message,
            intent=match.tag,
            # Grounded answers must use the matched dataset response, not a guess.
            verified_knowledge=local_reply if match.matched else "",
            history=history,
            retrieved_context=retrieved_context,
        )
        if generated:
            reply = generated
            source = "llm"
    elif (not match.matched) and rag_hits:
        # No LLM available: surface best retrieved local knowledge directly.
        top = rag_hits[0].chunk
        reply = top.text.split("Answer:", 1)[-1].strip() if "Answer:" in top.text else top.text
        source = "rag"

    suggestions = [] if (match.matched or rag_hits) else _suggestions(message, match.tag)
    conversations.add_exchange(conversation_id, message, reply)
    if store.enabled and user_id:
        store.add_message(conversation_id=conversation_id, user_id=user_id, role="user", content=message)
        store.add_message(
            conversation_id=conversation_id,
            user_id=user_id,
            role="assistant",
            content=reply,
            meta={
                "intent": match.tag,
                "confidence": round(match.confidence, 4),
                "matched": match.matched,
                "source": source,
                "match_reason": match.reason,
                "verified_note": local_reply if match.matched else None,
                "rag_hits": [
                    {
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
        intent=match.tag,
        confidence=round(match.confidence, 4),
        matched=match.matched,
        normalized=bot._clean(message),
        matches=[(tag, round(score, 4)) for tag, score in bot.top_matches(message)],
        source=source,
        llm_provider=llm.config.provider if source == "llm" else None,
        conversation_id=conversation_id,
        match_reason=match.reason,
        suggestions=suggestions,
        verified_note=local_reply if match.matched else None,
        rag_hits=[
            RagHitInfo(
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


@app.post("/knowledge/upload")
async def upload_knowledge(file: UploadFile = File(...), user: dict | None = Depends(get_current_user)):
    user_id = (user or {}).get("id")
    if not (store.enabled and user_id):
        raise HTTPException(status_code=400, detail="Supabase auth/storage not configured")
    name = (file.filename or "document.txt").strip()
    ext = os.path.splitext(name)[1].lower()
    if ext not in {".md", ".txt", ".csv"}:
        raise HTTPException(status_code=400, detail="Only .md, .txt, and .csv files are supported for now")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    raw = content.decode("utf-8", errors="ignore")
    if ext == ".csv":
        from src.rag import _csv_to_text
        text = _csv_to_text(raw)
    else:
        text = raw
    storage_path = store.upload_knowledge_file(user_id=user_id, filename=name, content=content, content_type=file.content_type or "text/plain")
    doc_id = store.record_knowledge_document(user_id=user_id, storage_path=storage_path or name, title=name, mime_type=file.content_type or "text/plain", size_bytes=len(content))

    # Chunk + embed + upsert to pgvector for this user
    from src.rag import _chunk_text, RagChunk
    chunks = []
    for i, chunk in enumerate(_chunk_text(text)):
        chunks.append(RagChunk(chunk_id=f"doc:{user_id}:{name}:{i}", source=name, text=chunk, kind="doc", tag=None))
    inserted = 0
    if chunks:
        store.delete_user_doc_chunks(user_id=user_id, source=name)
        embeddings = rag.embed_texts([c.text for c in chunks])
        if not embeddings:
            raise HTTPException(status_code=500, detail=f"Embedding failed: {rag.last_error or 'RAG model unavailable'}")
        inserted = store.upsert_rag_chunks(chunks, embeddings, user_id=user_id, doc_id=doc_id)
    return {"ok": True, "filename": name, "chunks": len(chunks), "indexed": inserted, "storage_path": storage_path}


@app.delete("/conversations/{conversation_id}", response_model=ClearResponse)
def clear_conversation(conversation_id: str, user: dict | None = Depends(get_current_user)) -> ClearResponse:
    cleared = conversations.clear(conversation_id)
    user_id = (user or {}).get("id")
    if store.enabled and user_id:
        cleared = store.clear_conversation(conversation_id=conversation_id, user_id=user_id) or cleared
    return ClearResponse(cleared=cleared)
