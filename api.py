"""FastAPI backend for the Next.js chat UI.

Run with: python -m uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import os
import re
import time
from collections import defaultdict, deque
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.chatbot import ChatBot
from src.code_explain import answer_sql_question_locally, detect_language, explain_sql_locally, looks_like_code_request, looks_like_codebase_question
from src.weather import extract_weather_place, looks_like_weather_question, resolve_and_get_weather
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
conversations = ConversationStore(max_turns=20, max_conversations=500)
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
    # Prevent unbounded growth in long-lived single-process runs.
    if len(_RATE_BUCKETS) > 2000:
        stale = [k for k, v in _RATE_BUCKETS.items() if not v or (v and v[-1] < cutoff)]
        for k in stale[:1000]:
            _RATE_BUCKETS.pop(k, None)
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
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    location_name: str | None = Field(default=None, max_length=120)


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

    # Live weather (local endpoint logic reused in chat). No API key required.
    if looks_like_weather_question(message):
        place = extract_weather_place(message)
        wants_current_location = bool(re.search(r"\b(my area|current location|near me|here|my location|my city|this area|around me)\b", message, re.IGNORECASE)) or not place
        used_client_location = False
        try:
            weather = None
            if place:
                weather = resolve_and_get_weather(place=place)
            elif wants_current_location and request.latitude is not None and request.longitude is not None:
                weather = resolve_and_get_weather(
                    place=request.location_name,
                    latitude=request.latitude,
                    longitude=request.longitude,
                    use_ip_fallback=False,
                )
                used_client_location = True
            elif wants_current_location:
                weather = resolve_and_get_weather(use_ip_fallback=True)
                used_client_location = True

            if weather is not None:
                reply = weather.summary
                if used_client_location and not (request.latitude is not None and request.longitude is not None):
                    reply += "\n\nNote: location was estimated from your network/IP. For exact local weather, allow location access in the browser."
                conversations.add_exchange(conversation_id, message, reply)
                if store.enabled and user_id:
                    store.ensure_conversation(conversation_id=conversation_id, user_id=user_id)
                    store.add_message(conversation_id=conversation_id, user_id=user_id, role="user", content=message)
                    store.add_message(
                        conversation_id=conversation_id,
                        user_id=user_id,
                        role="assistant",
                        content=reply,
                        meta={"intent": "weather", "confidence": 1.0, "matched": True, "source": "weather_api", "match_reason": "weather", "verified_note": weather.location_name, "rag_hits": []},
                    )
                return ChatResponse(
                    response=reply,
                    intent="weather",
                    confidence=1.0,
                    matched=True,
                    normalized=bot._clean(message),
                    matches=[(tag, round(score, 4)) for tag, score in bot.top_matches(message)],
                    source="weather_api",
                    llm_provider=None,
                    conversation_id=conversation_id,
                    match_reason="weather",
                    suggestions=[],
                    verified_note=weather.location_name,
                    rag_hits=[],
                )
        except Exception as e:
            if wants_current_location or place:
                reply = f"I couldn't fetch live weather right now ({type(e).__name__}). Try again, or ask like: 'weather in Karachi'."
                conversations.add_exchange(conversation_id, message, reply)
                if store.enabled and user_id:
                    store.ensure_conversation(conversation_id=conversation_id, user_id=user_id)
                    store.add_message(conversation_id=conversation_id, user_id=user_id, role="user", content=message)
                    store.add_message(conversation_id=conversation_id, user_id=user_id, role="assistant", content=reply, meta={"intent": "weather_error", "confidence": 0.0, "matched": False, "source": "weather_api", "match_reason": "weather_error", "verified_note": None, "rag_hits": []})
                return ChatResponse(
                    response=reply,
                    intent="weather_error",
                    confidence=0.0,
                    matched=False,
                    normalized=bot._clean(message),
                    matches=[(tag, round(score, 4)) for tag, score in bot.top_matches(message)],
                    source="weather_api",
                    llm_provider=None,
                    conversation_id=conversation_id,
                    match_reason="weather_error",
                    suggestions=["weather in Karachi", "what's the weather in London right now"],
                    verified_note=None,
                    rag_hits=[],
                )

    history = conversations.history(conversation_id)
    if store.enabled and user_id:
        store.ensure_conversation(conversation_id=conversation_id, user_id=user_id)
        db_history = store.history(conversation_id=conversation_id, user_id=user_id, limit=20)
        if db_history:
            history = db_history

    code_request = looks_like_code_request(message)
    recent_text = " ".join((m.get("content") or "") for m in history[-6:])
    sql_context = bool(re.search(r"\bsql\b|\bselect\b|\bfrom\b|\bjoin\b|\btable\b|\bcolumn\b|\bquery\b", recent_text, re.IGNORECASE))
    asks_example = bool(re.search(r"\b(example|sample|show me|give me|how do i|how can i|syntax)\b", message, re.IGNORECASE))
    conceptual_sql = bool(re.search(r"\b(sql|select|from|where|join|group\s+by|order\s+by|table|tables|column|columns|row|rows|query|statement|database)\b", message, re.IGNORECASE))
    codebase_context = bool(re.search(r"\b(codebase|code base|repo|repository|project|api\.py|src/|web/|endpoint|fastapi|next\.js|frontend|backend|rag|supabase)\b", recent_text, re.IGNORECASE))
    asks_codebase = looks_like_codebase_question(message)
    if asks_codebase:
        safe = "I can't help with questions about this project's internal codebase or implementation. I can help with general programming, SQL, or explain code you paste here."
        conversations.add_exchange(conversation_id, message, safe)
        if store.enabled and user_id:
            store.ensure_conversation(conversation_id=conversation_id, user_id=user_id)
            store.add_message(conversation_id=conversation_id, user_id=user_id, role="user", content=message)
            store.add_message(conversation_id=conversation_id, user_id=user_id, role="assistant", content=safe, meta={"intent": "guardrail_blocked", "confidence": 1.0, "matched": False, "source": "local", "match_reason": "project_codebase_blocked", "verified_note": None, "rag_hits": []})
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
            match_reason="project_codebase_blocked",
            suggestions=[],
            verified_note=None,
            rag_hits=[],
        )
    if not code_request:
        # Follow-ups like "show an example" after a SQL/code turn should stay in code mode.
        if (looks_like_code_request(recent_text) or sql_context) and (_FOLLOWUP_RE.search(message) or asks_example):
            code_request = True
        # Conceptual SQL questions should be answered directly, not routed to canned intents.
        elif conceptual_sql:
            msg_lower = message.lower()
            sql_signal = bool(re.search(r"\b(sql|table|tables|column|columns|row|rows|query|statement|database|clause|syntax|where|join|group\s+by|order\s+by|having|insert|update|delete|primary key|foreign key)\b", msg_lower))
            natural_select = bool(re.search(r"\bselect\b", msg_lower)) and not bool(re.search(r"\b(from|table|tables|column|columns|row|rows|query|statement|database|clause|syntax|asterisk|\*)\b", msg_lower))
            menu_from = bool(re.search(r"\bfrom the\b", msg_lower)) and not bool(re.search(r"\b(table|tables|database|query|statement|clause)\b", msg_lower))
            asks_sql = asks_example or bool(re.search(r"\b(what|how|why|when|difference|explain|mean|does|define)\b", msg_lower))
            if sql_signal and asks_sql and not natural_select and not menu_from:
                code_request = True
            elif re.search(r"\bselect\b.*\bfrom\b", msg_lower) and sql_signal and not menu_from:
                code_request = True
        # Codebase/repo explanation questions should use the code explainer path + code RAG.
        if not code_request and asks_codebase:
            code_request = True
        if not code_request and codebase_context and (_FOLLOWUP_RE.search(message) or asks_example or re.search(r"\b(explain|how|where|what|which|file|function|endpoint|flow)\b", message, re.IGNORECASE)):
            code_request = True
    code_language = detect_language(message) if code_request else ""
    if code_request and not code_language:
        # Recover language from recent context for follow-ups.
        code_language = detect_language(recent_text)
        if not code_language and (sql_context or re.search(r"\bsql\b|\bselect\b|\bfrom\b|\btable\b|\bcolumn\b", message, re.IGNORECASE)):
            code_language = "sql"
    codebase_question = bool(asks_codebase or codebase_context and code_request)

    match = bot.predict_intent(message)
    response_intent = "code_explain" if code_request else match.tag
    response_reason = "code_explain" if code_request else match.reason
    local_reply = bot.response_for(match)
    reply = local_reply
    source = "local"

    # Snippet explanations should focus on the pasted code, not on retrieved
    # documents (which may be OCR-noisy). Codebase/repo questions DO use local code RAG.
    has_code_snippet = bool("```" in message or re.search(r"\bselect\b[\s\S]{0,200}?\bfrom\b", message, re.IGNORECASE))
    retrieve = (not code_request) or (codebase_question and not has_code_snippet)
    retrieval_text = _retrieval_query(message, history) if retrieve else message

    # Prefer Supabase pgvector when configured; fall back to local in-memory RAG.
    rag_hits = []
    if retrieve and store.enabled and user_id and not codebase_question:
        try:
            q_emb = rag._model.encode([retrieval_text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0].tolist() if rag._model or rag._load_model() else None
            if q_emb is not None:
                # Fetch more candidates, then re-rank with lexical overlap.
                rag_hits = store.search_rag(
                    q_emb,
                    user_id=user_id,
                    top_k=max(rag.top_k * 4, 12),
                    min_score=rag.min_score,
                )
                rag_hits = RagIndex.rerank_hits(retrieval_text, rag_hits, top_k=rag.top_k)
        except Exception:
            rag_hits = []
    if retrieve and not rag_hits:
        search_k = max(rag.top_k, 5) if codebase_question else rag.top_k
        rag_hits = rag.search(retrieval_text, top_k=search_k, prefer_code=codebase_question) if rag.enabled else []
    retrieved_context = rag.format_hits(rag_hits)

    def code_fallback() -> str:
        local_explanation = explain_sql_locally(message)
        if local_explanation:
            return local_explanation
        local_answer = answer_sql_question_locally(message, history=history)
        if local_answer:
            return local_answer
        # Try extracting SQL from recent conversation context for follow-ups.
        recent_text_for_code = "\n".join(
            m.get("content", "")
            for m in history[-6:]
            if m.get("role") in {"user", "assistant"} and m.get("content")
        )
        local_from_context = explain_sql_locally(recent_text_for_code)
        if local_from_context:
            return local_from_context
        if codebase_question and rag_hits:
            files = []
            for h in rag_hits:
                if h.chunk.source not in files:
                    files.append(h.chunk.source)
                if len(files) >= 4:
                    break
            file_list = ", ".join(f"`{f}`" for f in files)
            top = rag_hits[0].chunk
            snippet = top.text[:500].strip()
            return (
                f"Relevant files: {file_list}.\n\n"
                f"From `{top.source}`:\n{snippet}\n\n"
                "AI phrasing is unavailable, so this is a direct code-context excerpt. Ask about a specific file/function for a deeper walkthrough."
            )
        label = code_language or "that snippet"
        if (code_language == "sql") or ("sql" in (message + " " + recent_text_for_code).lower()):
            return (
                "Use `SELECT` to choose columns and `FROM` to choose the table.\n\n"
                "Example:\n```sql\nSELECT * FROM jobs;\nSELECT name, department_name FROM employees;\n```"
                "\n- `*` means all columns.\n"
                "- Name specific columns to return only those columns."
            )
        return (
            f"The AI phrasing layer is off or unavailable, so I can't walk through {label} line by line right now. "
            "Paste the code/SQL or ask about a specific file in this repo and I'll use the indexed code context."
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


class WeatherRequest(BaseModel):
    place: str | None = Field(default=None, max_length=120)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    location_name: str | None = Field(default=None, max_length=120)


@app.get("/weather")
def weather_get(place: str | None = None, latitude: float | None = None, longitude: float | None = None, location_name: str | None = None):
    try:
        result = resolve_and_get_weather(place=place, latitude=latitude, longitude=longitude, use_ip_fallback=True)
        if location_name and not place and latitude is not None and longitude is not None:
            # preserve friendly label when coords were supplied
            result = result.__class__(**{**result.to_dict(), "location_name": location_name})
        return result.to_dict()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch weather: {type(e).__name__}: {str(e)[:160]}")


@app.post("/weather")
def weather_post(request: WeatherRequest):
    try:
        result = resolve_and_get_weather(
            place=request.place,
            latitude=request.latitude,
            longitude=request.longitude,
            use_ip_fallback=True,
        )
        if request.location_name and not request.place and request.latitude is not None and request.longitude is not None:
            result = result.__class__(**{**result.to_dict(), "location_name": request.location_name})
        return result.to_dict()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch weather: {type(e).__name__}: {str(e)[:160]}")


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


_FOLLOWUP_RE = re.compile(
    r"\b(it|that|this|those|them|its|their|previous|above|earlier|same|again|more|continue|elaborate|simplify|example|another)\b",
    re.IGNORECASE,
)


def _retrieval_query(message: str, history: list[dict[str, str]]) -> str:
    """Use recent context when the user sends a short follow-up."""
    text = " ".join((message or "").split()).strip()
    if not text or not history:
        return text
    # Code/SQL snippets and long, specific questions are usually self-contained.
    if "```" in text or len(text) > 180:
        return text
    is_followup = bool(_FOLLOWUP_RE.search(text)) or len(text.split()) <= 8
    if not is_followup:
        return text
    recent_users = [m.get("content", "").strip() for m in history if m.get("role") == "user" and m.get("content")]
    if not recent_users:
        return text
    context = " ".join(recent_users[-2:])[-500:]
    return f"{context}\n\nFollow-up question: {text}"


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
