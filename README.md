# Hybrid AI Chatbot â€” Local Intent Matching + Optional LLM Teaching

A topic-focused conversational learning assistant that combines **deterministic local intent detection** (NLTK + TF-IDF + cosine similarity) with an **optional LLM layer** (Groq, OpenAI, or Claude) for natural, teaching-style replies.

The local matcher decides *what* the user is asking and retrieves a verified note. The LLM, when enabled, decides *how* to explain it clearly. When no API key is configured, the chatbot still works fully offline using local knowledge-base responses.

> **Current topic:** Marine Life (`TOPIC_NAME=Marine Life`) â€” 21 concept tags, 395 patterns in `data/topic_intents.csv`, alongside the original demo intents.

---

## What This Project Is About

This project is a **hybrid AI chatbot architecture** for building trustworthy, configurable learning assistants. Instead of sending every message directly to an LLM, it uses a two-layer design:

1. **Local understanding layer** â€” preprocesses text, matches it to a known intent/topic using TF-IDF and cosine similarity, and selects a verified response/note from curated datasets.
2. **Optional AI phrasing layer** â€” passes the detected intent, verified note, topic focus, and recent conversation to a configured LLM so the reply feels natural, patient, and conversational.

The result is a chatbot that can teach a chosen subject, stay grounded in local notes, remember recent turns, and degrade gracefully to offline mode.

---

## Problem It Solves

Many chatbot projects fall into one of two extremes:

| Approach | Problem |
|---|---|
| **Pure rule/template chatbot** | Reliable but rigid; replies feel repetitive and struggle with natural conversation. |
| **Pure LLM chatbot** | Natural but can hallucinate, expose API keys if designed poorly, cost money per request, and fail when offline or rate-limited. |

This project solves that gap by providing:

- **Grounded answers** â€” the LLM receives a locally matched verified note instead of being asked to invent facts from scratch.
- **Deterministic intent routing** â€” intent detection stays local and inspectable; the LLM does not choose the intent.
- **Offline capability** â€” no API key required; local TF-IDF matching and dataset responses still work.
- **Safe fallback behavior** â€” if the LLM times out, rate-limits, returns empty text, or has no key, the API returns the local response with `"source": "local"`.
- **Server-side key handling** â€” API keys live in backend environment variables (`.env`), not in the browser.
- **Configurable topic learning** â€” replace `data/topic_intents.csv` and set `TOPIC_NAME` / `TOPIC_FOCUS` to teach a different subject without redesigning the system.
- **Quality guardrails** â€” the matcher rejects weak/ambiguous matches (low overlap, unknown content collapse) to avoid passing wrong verified notes to the LLM.

---

## How It Works

```text
Browser (Next.js, port 3000)
        â”‚  POST /chat { message, conversation_id }
        â–¼
FastAPI (Python, port 8000)
        â”‚
        â”œâ”€â”€ Local layer
        â”‚   â”œâ”€â”€ normalize text (tokenize, lemmatize, stopwords)
        â”‚   â”œâ”€â”€ TF-IDF vectorize + cosine similarity
        â”‚   â”œâ”€â”€ apply thresholds + match-quality guard
        â”‚   â””â”€â”€ select intent + verified local note
        â”‚       Sources: intents.json + data/*.csv
        â”‚
        â””â”€â”€ Optional AI layer (if enabled)
            â”œâ”€â”€ intent + verified note + TOPIC_NAME/TOPIC_FOCUS + last 10 turns
            â”œâ”€â”€ Groq / OpenAI / Claude
            â””â”€â”€ natural teaching reply
                â””â”€â”€ fallback to local reply on error/timeout/empty output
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
- **Better matcher generalization** â€” hybrid word+character TF-IDF, semantic embeddings, or reranking to improve unseen paraphrase accuracy.
- **Fresh paraphrase evaluation** â€” separate real-world eval sets beyond train/test splits to measure true generalization.
- **Richer topic tutoring** â€” multi-step lessons, quizzes, difficulty levels, and â€œexplain like Iâ€™m 12 / exam prepâ€ modes.
- **Better UI grounding** â€” show matched topic, citations/source note, confidence/debug info, and topic-aware suggestion chips.

### Product potential
- **Any-topic learning bot** â€” swap the topic CSV to teach biology, history, onboarding, company policies, product docs, or course material.
- **Internal knowledge assistant** â€” use verified internal notes/FAQ data with optional LLM phrasing while keeping routing auditable.
- **Low-cost AI deployment** â€” local-first design reduces LLM calls and allows free-tier/local-model operation.
- **Privacy-conscious assistant** â€” keys stay server-side; local mode can run without external AI calls. A local LLM (Ollama/LM Studio) can extend privacy further.

### Technical potential
- **Persistent conversation memory** â€” SQLite/Redis/file store instead of in-memory only.
- **Streaming responses** â€” SSE/token streaming for faster perceived UX.
- **Observability & evaluation** â€” intent/confidence/fallback-reason logs, slice metrics, rejection quality metrics.
- **Semantic retrieval** â€” embeddings for topic rows with TF-IDF guardrails/reranking.
- **Deployment-ready packaging** â€” Docker, CI, auth, rate limiting, and production hosting.

---

## Current Status

| Item | Status |
|---|---|
| Backend | FastAPI on `http://127.0.0.1:8000` |
| Frontend | Next.js chat UI on `http://localhost:3000` |
| Local matcher | NLTK + TF-IDF + cosine similarity |
| Optional LLM providers | Groq, OpenAI, Anthropic |
| Active default provider config | Groq (`openai/gpt-oss-20b`) when `GROQ_API_KEY` is set |
| Topic mode | Marine Life via `TOPIC_NAME`, `TOPIC_FOCUS`, `data/topic_intents.csv` |
| Tests | 44/44 passing (`unittest`) |
| Evaluation (held-out, seed 42, quality guard enabled) | 73.1% accuracy (385/527), accepted precision 92.8% |
| Evaluation slices | Demo/Kaggle: 80.3% (362/451), Marine topic: 30.3% (23/76) |
| Known blocker | Matcher generalization on unseen/paraphrased marine questions |

> The quality guard intentionally trades some recall for safer routing. It reduces wrong-but-confident matches by falling back when query-pattern overlap is weak or key content words are unknown.

---

## Project Structure

```text
.
â”œâ”€â”€ AI_AGENT.md                 # Detailed handoff/status for future agents
â”œâ”€â”€ README.md                   # Project overview and setup
â”œâ”€â”€ api.py                      # FastAPI endpoints: /health, /chat, DELETE /conversations/{id}
â”œâ”€â”€ intents.json                # Curated hand-written intents
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ topic_intents.csv       # Active topic knowledge base (Marine Life)
â”‚   â”œâ”€â”€ extra_intents.csv       # Additional small intent data
â”‚   â”œâ”€â”€ kaggle_*.csv            # Imported demo datasets
â”‚   â””â”€â”€ kaggle_datasets.md      # Dataset attribution notes
â”œâ”€â”€ reports/
â”‚   â””â”€â”€ evaluation.json         # Generated evaluation report
â”œâ”€â”€ scripts/
â”‚   â”œâ”€â”€ evaluate.py             # Held-out evaluation CLI
â”‚   â””â”€â”€ import_kaggle_datasets.py
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ chatbot.py              # TF-IDF matcher + quality guard
â”‚   â”œâ”€â”€ conversation.py         # In-memory conversation history
â”‚   â”œâ”€â”€ datasets.py             # JSON/CSV loading and merging
â”‚   â”œâ”€â”€ evaluation.py           # Split, metrics, slices, confusions
â”‚   â”œâ”€â”€ llm.py                  # LLM config/prompts/providers/fallback
â”‚   â”œâ”€â”€ nltk_setup.py           # NLTK data bootstrap/fallbacks
â”‚   â””â”€â”€ preprocessing.py        # Tokenize, lemmatize, stopwords
â”œâ”€â”€ tests/                      # unittest suite
â”œâ”€â”€ web/                        # Next.js frontend
â”‚   â”œâ”€â”€ app/page.tsx            # Chat UI
â”‚   â””â”€â”€ lib/types.ts            # Shared frontend types
â”œâ”€â”€ .env.example                # Safe environment template
â””â”€â”€ requirements.txt            # Python dependencies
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
TOPIC_NAME=Marine Life
TOPIC_FOCUS=Teach marine life clearly and accurately. Explain ocean concepts simply, use real examples, define scientific terms in plain language, and encourage curiosity.

# Matcher thresholds
CHATBOT_THRESHOLD=0.2
CHATBOT_IMPORTED_THRESHOLD=0.35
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
.\.venv\Scripts\python scripts/evaluate.py --allow-unknown-content
```

The evaluation report includes overall accuracy, per-intent metrics, confusion pairs, fallback reasons, accepted precision, and slices (`marine_topic` vs `demo_kaggle`).

---

## Customizing the Chatbot

### Teach a new topic

1. Set `TOPIC_NAME` and `TOPIC_FOCUS` in `.env`.
2. Replace rows in `data/topic_intents.csv`.
3. Use **one concept per tag** with multiple patterns and one verified answer per row concept.
4. Restart the API.

CSV format:

```csv
tag,pattern,response
topic_photosynthesis,what is photosynthesis,"Photosynthesis is the process plants use to convert light into chemical energy."
topic_photosynthesis,how do plants make food,"Plants make food by using sunlight, water, and carbon dioxide during photosynthesis."
```

### Add more datasets

Supported formats are JSON and CSV. By default the bot loads `intents.json` and files in `data/`.

```powershell
$env:CHATBOT_DATASETS="intents.json,data/my_topic.csv"
```

### Tune matching behavior

- `CHATBOT_THRESHOLD` â€” stricter/looser matching for curated intents.
- `CHATBOT_IMPORTED_THRESHOLD` â€” stricter cutoff for noisy imported datasets.
- `min_token_overlap` / `reject_unknown_content` (code/eval flags) â€” quality guard behavior.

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
| UI says â€œAPI offlineâ€ | Start uvicorn on port 8000; check `NEXT_PUBLIC_API_URL` |
| Replies say â€œknowledge baseâ€ | No LLM key/provider enabled; set provider key and restart API |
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
