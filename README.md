# Hybrid AI Chatbot — Local Intent Matching + Optional LLM Teaching

A configurable conversational assistant that combines **deterministic local intent detection** (NLTK + TF-IDF + cosine similarity), **RAG knowledge retrieval**, and an **optional LLM layer** (Groq, OpenAI, Anthropic, or Google Gemini) for natural replies.

The local matcher decides *what* the user is asking and retrieves a verified note. RAG retrieves relevant uploaded knowledge/docs. The LLM, when enabled, decides *how* to explain clearly. When no API key is configured, the chatbot still works using local knowledge-base responses.

> **Current mode:** General knowledge (`TOPIC_NAME=General Knowledge`). The legacy marine topic template in `data/topic_intents.csv` is opt-in and not loaded by default.

---

## What This Project Is About

This project is a **hybrid AI chatbot architecture** for building trustworthy, configurable learning assistants. Instead of sending every message directly to an LLM, it uses a two-layer design:

1. **Local understanding layer** — preprocesses text, matches it to a known intent/topic using TF-IDF and cosine similarity, and selects a verified response/note from curated datasets.
2. **Optional AI phrasing layer** — passes the detected intent, verified note, topic focus, and recent conversation to a configured LLM so the reply feels natural, patient, and conversational.

The result is a chatbot that can teach a chosen subject, stay grounded in local notes, remember recent turns, and degrade gracefully to offline mode.

---

## Problem It Solves

Many chatbot projects fall into one of two extremes:

| Approach | Problem |
|---|---|
| **Pure rule/template chatbot** | Reliable but rigid; replies feel repetitive and struggle with natural conversation. |
| **Pure LLM chatbot** | Natural but can hallucinate, expose API keys if designed poorly, cost money per request, and fail when offline or rate-limited. |

This project solves that gap by providing:

- **Grounded answers** — the LLM receives a locally matched verified note instead of being asked to invent facts from scratch.
- **Deterministic intent routing** — intent detection stays local and inspectable; the LLM does not choose the intent.
- **Offline capability** — no API key required; local TF-IDF matching and dataset responses still work.
- **Safe fallback behavior** — if the LLM times out, rate-limits, returns empty text, or has no key, the API returns the local response with `"source": "local"`.
- **Server-side key handling** — API keys live in backend environment variables (`.env`), not in the browser.
- **Configurable topic learning** — use `data/topic_intents.csv` as a template, set `TOPIC_NAME` / `TOPIC_FOCUS`, and opt in with `CHATBOT_DATASETS` to teach a different subject without redesigning the system.
- **Quality guardrails** — the matcher rejects weak/ambiguous matches (low overlap, unknown content collapse) to avoid passing wrong verified notes to the LLM.
- **Answer-quality tuning** — matched notes are authoritative while retrieved chunks are optional context; demo-only datasets are opt-in so they no longer hijack general questions; replies preserve bullets and code indentation.

---

## How It Works

```text
Browser (Next.js, port 3000)
        │  POST /chat { message, conversation_id }
        ▼
FastAPI (Python, port 8000)
        │
        ├── Local layer
        │   ├── normalize text (tokenize, lemmatize, stopwords)
        │   ├── TF-IDF vectorize + cosine similarity
        │   ├── apply thresholds + match-quality guard
        │   └── select intent + verified local note
        │       Sources: intents.json + data/*.csv
        │
        └── Optional AI layer (if enabled)
            ├── code/SQL snippet? → CODE_SYSTEM walkthrough (local SQL explainer fallback)
            ├── intent + verified note + TOPIC_NAME/TOPIC_FOCUS + last 10 turns
            ├── Groq / OpenAI / Claude / Gemini
            └── natural teaching reply
                └── fallback to local reply on error/timeout/empty output
```

### Key design decisions

- **LLM never chooses intent.** Local matching runs first.
- **Verified note is grounded input.** The AI layer is instructed to teach from the matched note.
- **Fallbacks are first-class.** `fallback` intent and quality guards prevent overconfident wrong routing.
- **Imported datasets are treated cautiously.** CSV/imported intents use a stricter threshold than curated JSON intents.
- **Conversation memory is short-term.** The API keeps the last 10 turns per conversation in memory.

---

## Potential

This project is a strong foundation for a practical, low-cost, and safer AI assistant. Natural next directions include:

### Near-term potential
- **Better matcher generalization** — hybrid word+character TF-IDF, semantic embeddings, or reranking to improve unseen paraphrase accuracy.
- **Fresh paraphrase evaluation** — separate real-world eval sets beyond train/test splits to measure true generalization.
- **Richer topic tutoring** — multi-step lessons, quizzes, difficulty levels, and “explain like I’m 12 / exam prep” modes.
- **Better UI grounding** — show matched topic, citations/source note, confidence/debug info, and topic-aware suggestion chips.

### Product potential
- **Any-topic learning bot** — swap the topic CSV to teach biology, history, onboarding, company policies, product docs, or course material.
- **Internal knowledge assistant** — use verified internal notes/FAQ data with optional LLM phrasing while keeping routing auditable.
- **Low-cost AI deployment** — local-first design reduces LLM calls and allows free-tier/local-model operation.
- **Privacy-conscious assistant** — keys stay server-side; local mode can run without external AI calls. A local LLM (Ollama/LM Studio) can extend privacy further.

### Technical potential
- **Persistent conversation memory** — SQLite/Redis/file store instead of in-memory only.
- **Streaming responses** — SSE/token streaming for faster perceived UX.
- **Observability & evaluation** — intent/confidence/fallback-reason logs, slice metrics, rejection quality metrics.
- **Semantic retrieval** — embeddings for topic rows with TF-IDF guardrails/reranking.
- **Deployment-ready packaging** — Docker, CI, auth, rate limiting, and production hosting.

---

## Current Status

| Item | Status |
|---|---|
| Backend | FastAPI on `http://127.0.0.1:8000` |
| Frontend | Next.js chat UI on `http://localhost:3000` |
| Local matcher | NLTK + TF-IDF + cosine similarity |
| Optional LLM providers | Groq, OpenAI, Anthropic, Google Gemini |
| Provider selection | `LLM_PROVIDER` if set, otherwise the first configured key |
| Topic mode | Configurable via `TOPIC_NAME`, `TOPIC_FOCUS`, datasets, and uploaded knowledge |
| Matcher features | TF-IDF, WordNet synonym expansion, quality guard |
| Code/query explanations | Deterministic snippet detection; LLM `CODE_SYSTEM` walkthrough; local SQL clause explainer fallback |
| Tests | 72/72 passing (`unittest`) |
| Evaluation (held-out, seed 42, quality guard + synonyms enabled) | 82.1% accuracy (436/531), accepted precision 89.9% |
| Evaluation slices | Reported by `scripts/evaluate.py` (domain slices depend on loaded data) |
| Remaining gap | Depends on domain data quality/coverage; measure with eval scripts |

> The quality guard intentionally trades some recall for safer routing. It reduces wrong-but-confident matches by falling back when query-pattern overlap is weak or key content words are unknown.
>
> Out-of-vocabulary query words are expanded with WordNet synonyms before scoring, so paraphrases such as "why do some sea creatures shine" reach `topic_bioluminescence`. When a curated pattern is at least as long as the query, its score is computed from the original wording too, which keeps specific matches such as "middle east" and "turtle risk" from being lost. Set `EXPAND_SYNONYMS=false` to disable expansion and `UNKNOWN_COVERAGE_FLOOR=0` to disable the unknown-content veto.

---

## Project Structure

```text
.
+-- AI_AGENT.md                 # Detailed handoff/status for future agents
+-- README.md                   # Project overview and setup
+-- api.py                      # FastAPI: /health, /chat, DELETE /conversations/{id}
+-- intents.json                # Curated hand-written intents
+-- data/
|   +-- topic_intents.csv       # Optional legacy topic template (opt-in only)
|   +-- extra_intents.csv       # Additional small intent data
|   +-- kaggle_*.csv            # Imported demo datasets
|   +-- kaggle_datasets.md      # Dataset attribution notes
+-- reports/
|   +-- evaluation.json         # Generated evaluation report
+-- scripts/
|   +-- evaluate.py             # Held-out evaluation CLI
|   +-- import_kaggle_datasets.py
+-- src/
|   +-- chatbot.py              # TF-IDF matcher + quality guard
|   +-- conversation.py         # In-memory conversation history
|   +-- datasets.py             # JSON/CSV loading and merging
|   +-- evaluation.py           # Split, metrics, slices, confusions
|   +-- llm.py                  # LLM config/prompts/providers/fallback
|   +-- nltk_setup.py           # NLTK data bootstrap/fallbacks
|   +-- preprocessing.py        # Tokenize, lemmatize, stopwords
|   +-- semantics.py            # WordNet synonyms for unknown query words
+-- tests/                      # unittest suite
+-- web/                        # Next.js frontend
|   +-- app/page.tsx            # Chat UI
|   +-- lib/types.ts            # Shared frontend types
+-- .env.example                # Safe environment template
+-- requirements.txt            # Python dependencies
```

---

## Setup

### 1. Create the Python environment

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download NLTK data

```powershell
.\.venv\Scripts\python setup_nltk.py
```

This fetches `punkt`, `punkt_tab`, `wordnet`, `omw-1.4`, and `stopwords`. The app also has lazy download/fallback behavior.

### 3. Configure environment

Copy `.env.example` to `.env` and set values as needed.

```dotenv
# Optional LLM provider: auto | anthropic | openai | google | groq | none
LLM_PROVIDER=google
GOOGLE_API_KEY=your_google_ai_studio_key_here
GOOGLE_MODEL=gemini-2.5-flash

# Topic configuration
TOPIC_NAME=General Knowledge
TOPIC_FOCUS=Answer clearly, use retrieved knowledge when it is relevant, and otherwise rely on general knowledge.

# Matcher thresholds
CHATBOT_THRESHOLD=0.2
CHATBOT_IMPORTED_THRESHOLD=0.35

# Match-quality guard + synonym expansion
CHATBOT_MIN_TOKEN_OVERLAP=0.34
CHATBOT_REJECT_UNKNOWN_CONTENT=1
CHATBOT_UNKNOWN_COVERAGE_FLOOR=0.5
CHATBOT_EXPAND_SYNONYMS=1
```

> Do **not** put API keys in `pyvenv.cfg`. Use `.env` or real environment variables. Never commit secrets.

### 4. Run the API

```powershell
.\.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Endpoints:

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status, intents, pattern count, LLM/topic info |
| `POST` | `/chat` | Send `{ message, conversation_id?, use_ai? }` |
| `DELETE` | `/conversations/{id}` | Clear in-memory conversation history |

Interactive docs: `http://localhost:8000/docs`

### 5. Run the Next.js frontend

```powershell
cd web
npm install
npm run dev
```

Open `http://localhost:3000`. The UI expects the API at `http://localhost:8000` by default.

Optional `web/.env.local`:

```dotenv
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

---

## Testing and Evaluation

Run tests:

```powershell
.\.venv\Scripts\python -m unittest discover -s tests
```

Run evaluation:

```powershell
.\.venv\Scripts\python scripts/evaluate.py --json reports/evaluation.json
```

Useful evaluation flags:

```powershell
.\.venv\Scripts\python scripts/evaluate.py --threshold 0.2 --imported-threshold 0.35
.\.venv\Scripts\python scripts/evaluate.py --min-token-overlap 0.34
.\.venv\Scripts\python scripts/evaluate.py --unknown-coverage-floor 0.5
.\.venv\Scripts\python scripts/evaluate.py --no-synonym-expansion
.\.venv\Scripts\python scripts/evaluate.py --allow-unknown-content
```

The evaluation report includes overall accuracy, per-intent metrics, confusion pairs, fallback reasons, accepted precision, and slices (`marine_topic` vs `demo_kaggle`).

---

## Customizing the Chatbot

### Teach a new topic

1. Set `TOPIC_NAME` and `TOPIC_FOCUS` in `.env`.
2. Edit `data/topic_intents.csv` (it is a template and is not loaded by default).
3. Opt in with `CHATBOT_DATASETS="intents.json,data/topic_intents.csv"`.
4. Use **one concept per tag** with multiple patterns and one verified answer per row concept.
5. Restart the API.

CSV format:

```csv
tag,pattern,response
topic_photosynthesis,what is photosynthesis,"Photosynthesis is the process plants use to convert light into chemical energy."
topic_photosynthesis,how do plants make food,"Plants make food by using sunlight, water, and carbon dioxide during photosynthesis."
```

### Add more datasets

Supported formats are JSON and CSV. By default the bot loads `intents.json` and the general intent files in `data/`. Demo-only files (`topic_intents.csv`, `kaggle_query_intents.csv`) are skipped unless you pass them explicitly.

```powershell
$env:CHATBOT_DATASETS="intents.json,data/my_topic.csv"
```

### Tune matching behavior

- `CHATBOT_THRESHOLD` — stricter/looser matching for curated intents.
- `CHATBOT_IMPORTED_THRESHOLD` — stricter cutoff for noisy imported datasets.
- `CHATBOT_MIN_TOKEN_OVERLAP` — minimum query-token coverage against the matched pattern.
- `CHATBOT_UNKNOWN_COVERAGE_FLOOR` — how much token coverage is required before an unknown content word is tolerated. Lower values accept more paraphrases; higher values reject more aggressively.
- `CHATBOT_REJECT_UNKNOWN_CONTENT` — set to `0` to disable the unknown-word veto entirely.
- `CHATBOT_EXPAND_SYNONYMS` — set to `0` to disable WordNet synonym expansion for out-of-vocabulary query words.

---

## Known Limitations

- **Marine paraphrase generalization is limited.** The current TF-IDF matcher can miss unseen wording; quality guards improve safety but increase fallbacks.
- **In-memory conversation store.** Conversations reset when the API restarts.
- **Small curated intents can be noisy in eval.** Some hand-written intents have few patterns.
- **LLM replies depend on provider availability.** Rate limits/network/key issues fall back to local responses.
- **Not a medical/legal/exam authority.** Topic notes are concise educational summaries; verify critical facts with authoritative sources.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `python` not found on Windows | Use `py -3.14` or `.\.venv\Scripts\python` |
| UI says “API offline” | Start uvicorn on port 8000; check `NEXT_PUBLIC_API_URL` |
| Replies say “knowledge base” | No LLM key/provider enabled; set provider key and restart API |
| LLM enabled but replies stay local | Check `/health.llm.last_error` |
| Every answer is fallback | Add patterns, lower thresholds carefully, or inspect normalized/top matches |
| Changed `.env` but no effect | Restart the API process |
| Port already in use | Run on another port and update frontend `NEXT_PUBLIC_API_URL` |

---

## Responsible Use

- Keep API keys out of source control and chat logs.
- Treat generated explanations as learning aids, not authoritative references for high-stakes decisions.
- Validate topic datasets before using them in education or production settings.
- Prefer grounded/local responses when correctness matters more than fluency.
