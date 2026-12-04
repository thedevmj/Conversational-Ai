# AI Agent Handoff — Conversational AI Project

**Updated:** 2026-12-03  
**Purpose:** Give any future AI agent a complete, safe snapshot of what has been
built, what is currently working, and what should be done next.

> **Secret rule:** The project `.env` contains API keys (for example
> `GROQ_API_KEY`). Never print, echo, paste, commit, or summarize their values.
> Refer to them only by variable name.

**Next session starts here:** The matcher generalization work and the frontend
rebuild (black ChatGPT-style UI with `HoloMosaic`, voice input, spoken replies)
are complete. The remaining open item is still the **marine paraphrase gap**:
49.4% held-out accuracy, and 19 of 21 marine fallbacks are blocked by the
`low_overlap` guard even when the underlying match scores 1.0. Fix the guard
policy, not the dataset. Do not add answers to improve matching.

Baseline before the matcher work: held-out accuracy 73.1% (385/527), marine
slice 30.3%, accepted precision 92.8%. Current verified state: held-out
accuracy **82.1% (436/531)**, marine slice **49.4%**, demo/Kaggle **87.7%**,
accepted precision **89.9%**, suite **53/53 passing**.

The original root cause is documented and fixed: sklearn's `TfidfVectorizer`
silently drops out-of-vocabulary words and preprocessing removes stopwords, so
a query could collapse to one generic token and score ~1.0 against an unrelated
short pattern (for example "why do some sea creatures shine" lost "shine" and
matched the `topic_overview` pattern "sea creatures"). The fix is algorithmic,
not more content: WordNet synonym expansion of OOV query words, an
unknown-content guard with a configurable floor, curated-vs-imported dataset
priority, and an original-query score floor for patterns at least as long as
the query. Do not add more answers to fix matching quality.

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
- [x] Verified live `/chat`: correct intent, `source=llm` for coral reef,
      octopus, and ocean coverage questions; `source=local` works.

### Matcher generalization — 2026-12-03

- [x] Added `src/semantics.py`: cached single-word WordNet synonym lookup with
      an offline/no-corpus fallback that returns an empty set.
- [x] `src/chatbot.py` now scores additional query variants where OOV content
      words are replaced by known synonyms. Variants are ranked by synonym
      frequency so the most likely replacement is tried first.
- [x] Unknown-word detection now counts only cleaned content tokens, so
      stopwords such as "some" are no longer treated as unknown vocabulary.
- [x] Unknown-content veto is configurable via `unknown_coverage_floor`
      (default `0.5`); `0` disables it.
- [x] Curated intents and imported intents use different rules: curated
      (`priority=1`) keeps the unknown-content guard, imported (`priority=0`)
      bypasses it because its nouns are dataset slots rather than topic words.
- [x] `src/datasets.py` promotes every row of `data/topic_intents.csv` to
      `priority=1`, not only tags with the `topic_` prefix
      (`learning_overview` was previously mis-ranked as imported noise).
- [x] Original-query score is retained for patterns at least as long as the
      query, so "middle east" and "turtle risk" keep their specific matches
      while short generic patterns cannot win.
- [x] Benchmarked guard policies: pure threshold lowering lost accepted
      precision; synonym expansion plus a relaxed floor won.
- [x] Final measured config: synonyms on, `unknown_coverage_floor=0.5`,
      `imported_threshold=0.35`.
- [x] Held-out evaluation: **82.1% (436/531)** overall, marine slice
      **49.4% (38/77)**, demo/Kaggle **87.7% (398/454)**, accepted precision
      **89.9% (485/531 accepted)**.
- [x] Verified probes: "why do some sea creatures shine" →
      `topic_bioluminescence`; "how are coral reefs constructed" →
      `topic_coral_reef`; unrelated text still falls back.
- [x] Live API smoke test: `/health` reports `status=ok`, 2634 patterns, 69
      intents; `/chat` returned intent `topic_bioluminescence` at 0.87.

> The held-out test set grew from 527 to 531 patterns when the curated topic CSV
> became `priority=1`, so compare percentages, not raw match counts, against the
> pre-change baseline (73.1% accuracy, 30.3% marine, 92.8% accepted precision).

### Frontend rebuild + voice — 2026-12-03

- [x] Rebuilt `web/app/page.tsx` and `web/app/globals.css` as a black,
      ChatGPT-style interface: sidebar (brand, New chat, thread, knowledge
      stats, AI phrasing, spoken-replies switch), top bar, centered thread,
      two-column suggestion cards, docked composer, and a responsive mobile
      drawer.
- [x] Installed the React Bits `HoloMosaic` WebGL component and used it as the
      empty-state hero/ambient panel (`web/components/HoloMosaic.tsx`).
- [x] Added the Tailwind v4 + shadcn scaffolding required by the registry item:
      `web/components.json`, `web/postcss.config.mjs`, `web/lib/utils.ts`,
      `web/components/ui/button.tsx`.
- [x] Added `web/app/icon.svg`; Next.js serves it as the favicon (`/icon.svg`)
      and the previous 404 is gone.
- [x] Assistant replies render lightweight markdown: `**bold**` becomes
      `<strong>` and newlines become line breaks, instead of showing raw
      asterisks.
- [x] Added browser voice input in the composer (mic button) using the Web
      Speech API (`SpeechRecognition` / `webkitSpeechRecognition`). Interim
      text fills the composer; the final transcript is sent automatically.
      Permission and no-speech errors show a dismissible status bar.
- [x] Added spoken replies (text-to-speech) with `speechSynthesis`: a top-bar
      speaker toggle and a sidebar "Spoken replies" switch. It speaks the
      assistant answer, strips markdown, and is fully defensive — a TTS failure
      can never break the chat request.
- [x] Voice is 100% client-side. It adds **no API keys, no backend endpoints,
      and no Python dependencies**; the existing `/chat` flow is unchanged.
- [x] Voice controls render only when the browser supports the API, with
      `aria-pressed`/labels and a listening pulse for accessibility.
- [x] Verified in headless Chrome with injected fake speech APIs: the voice
      transcript reaches `/chat`, bold renders, TTS speaks the reply, the
      mobile composer keeps the mic visible, and there are no console errors.
- [x] `bun x tsc --noEmit` and `bun run build` both pass; `/icon.svg` is a
      generated static route.

### Tests

- [x] Current suite: **53 tests, all passing**.
- [x] Covers preprocessing, intent matching, thresholds, dataset priority,
      response selection, dataset loading/merging, topic template loading,
      topic config, evaluation split, LLM prompts, provider request shapes,
      provider config/request shapes, conversation memory, synonym expansion,
      the unknown-coverage floor, curated vs imported guard behavior, and
      synonym-specificity regressions.

---

## 4. Current verified state

| Item | Status |
|---|---|
| API | `http://127.0.0.1:8000` reachable; restart after backend changes |
| UI | `http://localhost:3000`; black ChatGPT-style layout with `HoloMosaic` hero |
| Voice | Client-side Web Speech API input + `speechSynthesis` output; Chrome/Edge recommended |
| Frontend build | `bun run build` passes; `bun x tsc --noEmit` passes |
| Provider | Auto-detected from configured keys; `.env` currently uses Google Gemini |
| Model | Provider default (`gemini-2.5-flash` for Google) unless `LLM_MODEL` overrides |
| `/health` | `status=ok`, `llm.enabled=True`, no `last_error` |
| Live chat | `source=llm`, correct intent for marine probes |
| Dataset size | 2,634 patterns; 69 intents; 21 marine tags |
| Tests | 53/53 pass |
| Evaluation | 82.1% — 436/531 correct (marine slice 49.4%; demo/Kaggle 87.7%) |
| Accepted precision | 89.9% — 485/531 accepted |
| Workspace | Git repo on `main`; changes uncommitted on top of `0891de8` |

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
| `web/app/page.tsx` | Next.js chat UI, voice input, spoken replies, persistence |
| `web/app/globals.css` | Black ChatGPT-style design system and voice/listening styles |
| `web/app/icon.svg` | Favicon served by Next.js at `/icon.svg` |
| `web/components/HoloMosaic.tsx` | React Bits WebGL mosaic used as the hero panel |
| `web/components.json` | shadcn config with the `@react-bits` registry mapping |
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

Start the UI (the project now uses Bun + Tailwind v4):

```powershell
cd web
bun install      # first run only
bun run dev
```

Typecheck and build the UI:

```powershell
cd web
bun x tsc --noEmit
bun run build
```

> `web/AGENTS.md` requires reading the bundled Next.js docs under
> `web/node_modules/next/dist/docs/` before editing App Router code. This
> Next.js version has breaking changes versus older examples.

---

## 7. Rules for future agents

1. **Never expose API keys.** Do not print `.env`, do not echo variables,
   do not include keys in reports or terminal output.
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
10. Voice input/output is intentionally client-side (Web Speech API +
    `speechSynthesis`). Do not stream audio to the backend or add an audio API
    key without an explicit product decision; no such endpoint exists today.
11. After editing the frontend, run `bun x tsc --noEmit` and `bun run build`,
    then verify the page renders, `HoloMosaic` initializes, and the browser
    console is clean.

---

## 8. Remaining / next tasks

Done on 2026-12-01:

- [x] AI mode decided: **hybrid** (LLM phrases, local matcher routes).
- [x] Topic supplied: **Marine Life**.
- [x] Placeholder rows replaced with verified marine-life rows.
- [x] **17–24 patterns** per topic intent (21 tags, 395 patterns).
- [x] Evaluation re-run; `reports/evaluation.json` updated.

Done on 2026-12-03 (matcher generalization):

- [x] **Match-quality guard** in `src/chatbot.py`: unknown content words and low
      token overlap can veto a match, with a configurable floor.
- [x] **WordNet synonym expansion** for OOV query words instead of only
      lowering thresholds.
- [x] Curated vs imported dataset priority, including the topic CSV.
- [x] Regression tests and a fresh held-out report.

Done on 2026-12-03 (frontend rebuild + voice):

- [x] Black ChatGPT-style UI with `HoloMosaic`, sidebar, docked composer,
      markdown-bold rendering, favicon, and a responsive mobile drawer.
- [x] Voice input via the Web Speech API, with live interim text, automatic
      send on the final transcript, and permission/no-speech error states.
- [x] Spoken replies via `speechSynthesis`, with top-bar and sidebar toggles.
- [x] `bun run build` and `bun x tsc --noEmit` pass; browser smoke test passes.

Next, in priority order:

- [ ] **Fix the `low_overlap` guard (the real marine blocker).** 19 of 21 marine
      fallbacks are `low_overlap`, including underlying matches that score 1.0.
      Prototype a policy that combines match score and coverage instead of
      vetoing on coverage alone, then re-benchmark precision. The hybrid
      word+char `TfidfVectorizer` was already tested and rejected (82.1%→82.3%
      overall, marine unchanged), so do not repeat it.
- [ ] **Widen the remaining paraphrase gap.** Marine is 49.4% (up from 30.3%)
      with 27.3% fallback and 18 wrong-but-confident answers. Best remaining
      option is a **semantic layer** with sentence embeddings for topic rows,
      using TF-IDF as guardrails/reranking. It adds a dependency and startup
      cost.
- [ ] Investigate the top confusions: `route_chat → fallback`,
      `topic_coral_bleaching → fallback`, `topic_overview → topic_conservation`,
      `shop_product_query → features`.
- [ ] Consider persisting conversation memory instead of keeping it in RAM.
- [ ] Commit the uncommitted work on `main`; keep `.env` ignored. New frontend
      files (`bun.lock`, `components/`, `components.json`, `lib/utils.ts`,
      `postcss.config.mjs`, `app/icon.svg`, `src/semantics.py`) are currently
      untracked.

---

## 9. Known limitations

- **Local matcher generalization is still the weakest area.** Held-out marine
  accuracy is 49.4% with 27.3% fallback and 18 wrong-but-confident answers.
  Synonym expansion and the guard cut the original collapse bug, but unseen
  wording still loses to short generic patterns. The LLM often answers
  correctly anyway, but a misrouted question can still pass a wrong "verified
  note" to the model. See section 8 for options.
- Synonym expansion is enabled by default and can slightly change routes for
  short chit-chat: "make me laugh" needs its `joke` pattern, and "I need to
  leave" can land on `shop_others` rather than `goodbye`. Set
  `EXPAND_SYNONYMS=false` to compare behavior.
- The marine dataset is a solid demo, not an exam-grade syllabus; facts are
  short summaries and some figures are widely-cited estimates.
- **Voice support depends on the browser.** Speech recognition is unavailable
  in some browsers/contexts, so the mic button hides when unsupported. Chrome
  and Edge are the best targets. Recognition may use a browser/OS speech
  service, so it is not guaranteed to be fully offline.
- Spoken replies use the OS/browser voice list; quality and available accents
  vary by machine. TTS is best-effort and never blocks the chat.
- Voice transcripts are sent as normal text and stored with the thread in
  `localStorage` (last 50 messages); we do not record or upload audio.
- Local mode will always sound more template-based than LLM mode.
- Some hand-written intents have only 1–3 patterns, so their evaluation scores
  are noisy.
- Conversation memory is in-memory only and resets when the API restarts.
- Provider free-tier limits can still cause 429s or quota errors; the app falls
  back locally, and `/health → llm.last_error` will show the failure.
