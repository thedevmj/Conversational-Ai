# AI Agent Handoff — Conversational AI Project

**Updated:** 2026-12-01  
**Purpose:** Give any future AI agent a complete, safe snapshot of what has been
built, what is currently working, and what should be done next.

> **Secret rule:** The project `.env` contains `GROQ_API_KEY`. Never print, echo,
> paste, commit, or summarize its value. Refer to it only by variable name.

**Next session starts here:** On 2026-12-01 the user chose to **keep the hybrid
Groq mode** and gave the topic: **Marine Life**. The placeholder
`data/topic_intents.csv` was replaced with a real marine-life knowledge base:
21 concept tags, 395 patterns (17–24 per tag), one verified answer per tag.
`TOPIC_NAME=Marine Life` and `TOPIC_FOCUS` were set in `.env`. Tests still pass
39/39; held-out accuracy is now 84.3% (444/527).

The open decision for the next session is **matcher generalization**, not more
content. On 42 brand-new paraphrases the local matcher scored only 61.9%
(the marine slice of held-out accuracy is 51.9%). Root cause: sklearn's
`TfidfVectorizer` silently drops out-of-vocabulary words and preprocessing
removes stopwords, so a query can collapse to one generic token and score ~1.0
against an unrelated short pattern (for example "why do some sea creatures
shine" loses "shine" and matches the `topic_overview` pattern "sea creatures").
Options are listed in section 8. Do not add more answers to fix this; the issue
is the matching algorithm, not the facts.

---

## 1. Objective

Build a usable hybrid chatbot that:

- keeps **intent detection local and deterministic** with NLTK + TF-IDF;
- uses an **optional LLM** only to phrase replies and answer general topic
  questions;
- works fully offline when no API key is configured;
- supports a **configurable topic-learning mode** for future subject data;
- exposes a FastAPI backend on port **8000** and a Next.js UI on port **3000**.

Current provider is **Groq free tier** using `openai/gpt-oss-20b`.
Claude and OpenAI adapters also exist but are not the active provider.

---

## 2. Current architecture

```text
Browser (Next.js, port 3000)
        │ POST /chat { message, conversation_id }
        ▼
FastAPI (Python, port 8000)
        │
        ├── local: normalize → TF-IDF → cosine similarity → intent → verified note
        │             sources: intents.json + data/*.csv
        │
        └── optional AI layer:
                  intent + verified note + TOPIC_NAME/TOPIC_FOCUS + last 10 turns
                  → Groq / OpenAI / Claude → natural teaching reply
```

The LLM never chooses the intent. Local matching runs first. If the provider
fails, is rate-limited, or returns empty text, the API silently uses the local
reply and marks `"source": "local"`.

---

## 2.5 API-role clarification — 2026-11-30

User asked: **“whaats the point if the ai has to ask through api in chatbot”**

Explanation given:

- There are two different APIs:
  1. **Our FastAPI** at `localhost:8000/chat` — the browser calls this.
  2. **The Groq API** — our backend calls this only when a key is configured.
- The browser must not hold `GROQ_API_KEY`; keeping it server-side prevents key
  theft.
- The local NLTK + TF-IDF matcher decides the intent and verified answer. The
  LLM only phrases or teaches from that answer.
- Setting `LLM_PROVIDER=none` removes all external AI calls. The bot still works
  offline, but replies show **knowledge base** instead of **AI reply**.
- A local LLM via Ollama/LM Studio is also possible. It still uses a local HTTP
  API, but needs no external key and keeps data on the machine.

**No code was changed for this question.** It is an open product-direction
decision for the next session.

---

## 3. Completed tasks up to now

### Core chatbot

- [x] Created Python virtual environment `.venv`.
- [x] Installed dependencies from `requirements.txt`.
- [x] Added NLTK setup with offline fallbacks (`src/nltk_setup.py`,
      `setup_nltk.py`).
- [x] Built preprocessing: tokenize → lemmatize → stopword handling
      (`src/preprocessing.py`).
- [x] Built local intent matcher with `TfidfVectorizer` + cosine similarity
      (`src/chatbot.py`).
- [x] Added CLI client with debug mode (`src/cli.py`).

### Datasets and matching quality

- [x] Kept hand-written `intents.json` as the curated source.
- [x] Integrated three small Kaggle-derived CSV datasets:
  - `data/kaggle_query_intents.csv`
  - `data/kaggle_email_intents.csv`
  - `data/kaggle_shop_intents.csv`
- [x] Rejected the oversized 80.7 MB `matleonard/nlp-course` dataset.
- [x] Added generic `data/extra_intents.csv`.
- [x] Added dataset priority: JSON intents outrank imported CSV intents on ties.
- [x] Added separate thresholds:
  - `CHATBOT_THRESHOLD=0.2` for hand-written JSON
  - `CHATBOT_IMPORTED_THRESHOLD=0.35` for imported CSV
- [x] Added curated `features` intent so “what are your features?” answers
      correctly instead of being stolen by shop data.
- [x] Added `bot_feedback` intent for complaints like “replies are too weak”.
- [x] Replaced generic imported shop replies with intent-specific replies.
- [x] Improved fallback wording.

### Evaluation harness

- [x] Added `src/evaluation.py` and `scripts/evaluate.py`.
- [x] Added deterministic 80/20 stratified train/test split.
- [x] Kept ambiguous patterns in training only.
- [x] Generated `reports/evaluation.json`.
- [x] Current result: **89.8% accuracy — 404/450 correct**.

### Backend API

- [x] Added FastAPI app in `api.py`.
- [x] Endpoints:
  - `GET /health`
  - `POST /chat`
  - `DELETE /conversations/{conversation_id}`
- [x] Added per-conversation memory (`src/conversation.py`): last 10 turns,
      max 500 conversations.
- [x] API responses include `source`, `llm_provider`, `conversation_id`,
      `intent`, `confidence`, `matched`, `normalized`, and `matches`.
- [x] `/health` reports provider state and `llm.last_error` for debugging.
- [x] Added `.env` loading via `python-dotenv` before the LLM client is created.

### Frontend

- [x] Built Next.js chat UI in `web/app/page.tsx`.
- [x] UI sends and stores `conversation_id`.
- [x] UI shows **AI reply** vs **knowledge base** badges.
- [x] UI shows API/provider status from `/health`.
- [x] “Clear chat” also calls `DELETE /conversations/{id}`.
- [x] Production build was verified successfully.

### LLM layer

- [x] Added `src/llm.py` with no third-party SDK — uses `urllib`.
- [x] Supported providers: `anthropic`, `openai`, `groq`, and `none`.
- [x] `LLM_PROVIDER=auto` order: Claude → OpenAI → Groq.
- [x] Added grounded, general, and strict prompt modes.
- [x] Added silent local fallback on errors, timeouts, rate limits, and empty
      provider output.
- [x] Added `LLM_ALLOW_GENERAL_FALLBACK` to control unmatched-question behavior.

### Groq integration

- [x] Added `GROQ_URL = https://api.groq.com/openai/v1/chat/completions`.
- [x] Added `GROQ_API_KEY`, `GROQ_MODEL`, default model `openai/gpt-oss-20b`.
- [x] Fixed key placement: moved the key out of `.venv/pyvenv.cfg` into `.env`.
      **Value was never printed.**
- [x] Removed the invalid `groq_Api_key` entry from `pyvenv.cfg`.
- [x] Added Groq-compatible headers, including a browser-like `User-Agent`.
- [x] Added `reasoning_effort: low` and `include_reasoning: false` for GPT-OSS.
- [x] Increased Groq default `LLM_MAX_TOKENS` to 512 to avoid empty/truncated
      answers caused by reasoning-token overhead.
- [x] Added `/health → llm.last_error`; a stale process with an old invalid key
      was diagnosed this way and fixed by restarting the API.
- [x] Verified live Groq replies return `source=llm`, `llm_provider=groq`.

### Topic-learning mode

- [x] Added configurable `TOPIC_NAME` and `TOPIC_FOCUS`.
- [x] Added placeholder dataset `data/topic_intents.csv`.
- [x] Placeholder data is loaded **alongside** existing demo intents, not as a
      replacement.
- [x] Added `learning_overview` patterns so questions like “what will I learn
      here?” and “how should I study with you?” route locally.
- [x] Updated LLM prompts to teach the configured topic, explain simply, give
      examples, and check understanding.
- [x] Grounded prompt now explicitly says a verified note was matched, so the
      model does not incorrectly reply “I have no note”.
- [x] General fallback can explain the configured topic from general knowledge
      by default; set `LLM_ALLOW_GENERAL_FALLBACK=0` to keep it strict.

### Marine life topic mode — 2026-12-01

- [x] User chose **hybrid Groq mode** (no code change) and the topic **Marine Life**.
- [x] Set `TOPIC_NAME=Marine Life` and a marine-focused `TOPIC_FOCUS` in `.env`.
      The key value was never read or printed.
- [x] Replaced the placeholder `data/topic_intents.csv` with a real knowledge base:
      **21 concept tags, 395 patterns (17–24 per tag)**, one verified answer per tag.
- [x] Chose **one tag per concept** on purpose: `ChatBot.response_for` uses
      `random.choice`, so mixing several different answers under one tag would
      return the wrong fact. (The README's `topic_stage` example has this flaw.)
- [x] Topics covered: overview, ocean coverage, depth zones, plankton, food web,
      coral reefs, coral bleaching, fish, blue whale, echolocation,
      bioluminescence, octopus, sea turtles, deep sea, coastal ecosystems,
      threats, plastic, conservation, salinity, tides/currents, learning overview.
- [x] Fixed two routing collisions found by probing: bare `go` patterns stole
      "I have to go"; the word "called" in a reef pattern stole "what are you
      called". Rephrased both.
- [x] Verified live `/chat`: correct intent, `source=llm`, `provider=groq` for
      coral reef, octopus, and ocean coverage questions; `source=local` works.
- [x] Added a fresh-paraphrase probe: **61.9%** (26/42) on unseen questions.
      Held-out evaluation: **84.3% (444/527)** overall, of which the marine
      slice is **51.9% (41/79)** and demo/Kaggle stays at **90.0% (403/448)**.

### Tests

- [x] Current suite: **39 tests, all passing**.
- [x] Covers preprocessing, intent matching, thresholds, dataset priority,
      response selection, dataset loading/merging, topic template loading,
      topic config, evaluation split, LLM prompts, provider request shapes,
      Groq config/request shape, and conversation memory.

---

## 4. Current verified state

| Item | Status |
|---|---|
| API | `http://127.0.0.1:8000` reachable |
| UI | `http://localhost:3000` returns HTTP 200 |
| Provider | Groq enabled |
| Model | `openai/gpt-oss-20b` |
| `/health` | `status=ok`, `llm.enabled=True`, no `last_error` |
| Live chat | `source=llm`, `llm_provider=groq` |
| Dataset size | 2,623 patterns; 21 marine tags with 17–24 patterns each |
| Tests | 39/39 pass |
| Evaluation | 84.3% — 444/527 correct (marine slice 51.9%; demo/Kaggle 90.0%) |
| Fresh paraphrases | 61.9% — 26/42 unseen questions |
| Workspace | Not a git repo; changes are uncommitted |

If the browser shows `ERR_CONNECTION_REFUSED`, the API was likely restarted.
Check with:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

---

## 5. Important files

| File | Role |
|---|---|
| `api.py` | FastAPI app, dataset loading, `/health`, `/chat`, conversation clearing |
| `src/chatbot.py` | TF-IDF + cosine intent matcher |
| `src/datasets.py` | JSON/CSV loading, merging, priority |
| `src/preprocessing.py` | Tokenize, lemmatize, stopwords |
| `src/llm.py` | LLM config, prompts, Claude/OpenAI/Groq adapters |
| `src/conversation.py` | Bounded conversation memory |
| `src/evaluation.py` | Evaluation metrics and split |
| `scripts/evaluate.py` | CLI evaluation report generator |
| `intents.json` | Hand-written curated intents |
| `data/topic_intents.csv` | Marine life knowledge base: 21 tags, 395 patterns — edit this to teach more |
| `data/kaggle_*.csv` | Small imported public datasets |
| `reports/evaluation.json` | Generated accuracy report |
| `.env` | Real runtime config; contains the Groq key — never expose it |
| `.env.example` | Safe template with variable names only |
| `README.md` | User-facing setup and customization guide |
| `web/app/page.tsx` | Next.js chat UI |
| `web/lib/types.ts` | Shared frontend types |
| `web/AGENTS.md` | Required Next.js agent rules — read before editing web code |

---

## 6. Environment and commands

Use the project virtualenv Python explicitly:

```powershell
.\.venv\Scripts\python
```

Run tests:

```powershell
.\.venv\Scripts\python -m unittest discover -s tests
```

Regenerate the evaluation report:

```powershell
.\.venv\Scripts\python scripts/evaluate.py --json reports/evaluation.json
```

Start the API:

```powershell
.\.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Restart the API after changing `.env`, `src/llm.py`, `api.py`, or datasets:

```powershell
$conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
foreach ($c in $conns) { Stop-Process -Id $c.OwningProcess -Force }
.\.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Start the UI:

```powershell
cd web
npm run dev
```

---

## 7. Rules for future agents

1. **Never expose the Groq key.** Do not print `.env`, do not echo variables,
   do not include the key in reports or terminal output.
2. **Do not put API keys in `pyvenv.cfg`.** Python ignores unknown entries there.
3. Keep intent detection local. The LLM should phrase/teach, not replace the
   classifier.
4. Restart the API after environment or backend code changes. A stale process
   previously caused a false `401 Invalid API Key` even after the key was fixed.
5. Treat imported CSV intents as noisy; keep `CHATBOT_IMPORTED_THRESHOLD` higher
   than `CHATBOT_THRESHOLD`.
6. Preserve the `fallback` intent — dataset validation requires it.
7. If editing Next.js code, follow `web/AGENTS.md` and read the relevant guide
   under `web/node_modules/next/dist/docs/` first.
8. Run the full test suite before declaring work complete.
9. If adding topic data, edit `data/topic_intents.csv`; do not delete the demo
   intents unless the user explicitly asks to replace them.

---

## 8. Remaining / next tasks

Done on 2026-12-01:

- [x] AI mode decided: **hybrid Groq**.
- [x] Topic supplied: **Marine Life**.
- [x] Placeholder rows replaced with verified marine-life rows.
- [x] **17–24 patterns** per topic intent (21 tags, 395 patterns).
- [x] Evaluation re-run; `reports/evaluation.json` updated.

Next, in priority order:

- [ ] **Decide how to improve matcher generalization — the real blocker.**
      Measured **61.9%** on unseen paraphrases. Root cause is architectural:
      `TfidfVectorizer` silently drops out-of-vocabulary words and preprocessing
      removes stopwords, so a short query can collapse onto a generic pattern and
      score ~1.0 against the wrong tag. Options:
  - [ ] **Match-quality guard** in `src/chatbot.py`: keep raw OOV tokens and
        reject a match when the query contains unknown content words or has low
        token overlap. Fewer wrong answers, more fallbacks for the LLM to handle.
        Needs new unit tests.
  - [ ] **Character n-gram / hybrid word+char** `TfidfVectorizer` for typo and
        paraphrase tolerance. Small code change; re-tune thresholds.
  - [ ] **Semantic layer** with sentence embeddings for the topic rows. Best
        quality, adds a dependency and startup cost.
- [ ] Optionally expose `TOPIC_NAME` in `/health` and show it in the UI header.
- [ ] Optionally make the UI suggestion chips marine-specific.
- [ ] Consider persisting conversation memory instead of keeping it in RAM.
- [ ] If the workspace becomes a git repo, commit the project and keep `.env`
      ignored.

---

## 9. Known limitations

- **Local matcher generalization is weak on unseen wording.** Held-out marine
  accuracy is 51.9% and brand-new paraphrases score 61.9%. The cause is
  architectural (OOV tokens dropped + stopword removal), not missing facts. The
  LLM often answers correctly anyway, but a misrouted question can still pass a
  wrong "verified note" to the model. See section 8 for options.
- The marine dataset is a solid demo, not an exam-grade syllabus; facts are
  short summaries and some figures are widely-cited estimates.

- The placeholder topic dataset is intentionally generic; it is not a real
  subject yet.
- Local mode will always sound more template-based than LLM mode.
- Some hand-written intents have only 1–3 patterns, so their evaluation scores
  are noisy.
- Conversation memory is in-memory only and resets when the API restarts.
- Groq free-tier limits can still cause 429s; the app falls back locally, and
  `/health → llm.last_error` will show the failure.
