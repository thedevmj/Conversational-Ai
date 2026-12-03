"""FastAPI backend for the Next.js chat UI.

Run with: python -m uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import os
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.chatbot import ChatBot
from src.conversation import ConversationStore
from src.datasets import DEFAULT_DATASETS
from src.llm import LLMClient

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


bot = ChatBot(
    intents_path=_extra_datasets or DEFAULT_DATASETS,
    threshold=_env_float("CHATBOT_THRESHOLD", 0.2),
    imported_threshold=_env_float("CHATBOT_IMPORTED_THRESHOLD", 0.35),
)

llm = LLMClient()
conversations = ConversationStore(max_turns=10, max_conversations=500)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    conversation_id: str | None = Field(default=None, max_length=100)
    use_ai: bool = True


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


class LLMInfo(BaseModel):
    enabled: bool
    provider: str
    model: str
    reason: str | None
    general_fallback: bool
    last_error: str | None = None
    topic_name: str | None = None
    topic_focus: str | None = None


class HealthResponse(BaseModel):
    status: str
    pattern_count: int
    intents: list[str]
    topic_name: str
    llm: LLMInfo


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
        llm=LLMInfo(**info),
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
def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()
    conversation_id = request.conversation_id or uuid4().hex

    match = bot.predict_intent(message)
    local_reply = bot.response_for(match)
    reply = local_reply
    source = "local"

    if request.use_ai and llm.enabled:
        generated = llm.generate(
            user_message=message,
            intent=match.tag,
            # Grounded answers must use the matched dataset response, not a guess.
            verified_knowledge=local_reply if match.matched else "",
            history=conversations.history(conversation_id),
        )
        if generated:
            reply = generated
            source = "llm"

    suggestions = [] if match.matched else _suggestions(message, match.tag)
    conversations.add_exchange(conversation_id, message, reply)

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
    )


@app.delete("/conversations/{conversation_id}", response_model=ClearResponse)
def clear_conversation(conversation_id: str) -> ClearResponse:
    return ClearResponse(cleared=conversations.clear(conversation_id))
