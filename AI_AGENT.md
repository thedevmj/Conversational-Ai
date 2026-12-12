# AI Agent Handoff — Conversational AI Project

**Updated:** 2026-12-10  
**Purpose:** Give any future AI agent a complete, safe snapshot of what has been
built, what is currently working, and what should be done next.

> **Secret rule:** `.env` and `web/.env.local` contain secrets (e.g. `GROQ_API_KEY`,
> Supabase DB URL/keys, Supabase anon/publishable key). Never print, echo, paste,
> commit, or summarize their values. Refer to them only by variable name.

## Current status (latest)

- **Backend tests:** `72/72` passing (`.\.venv\Scripts\python -m unittest discover -s tests`, 2026-12-10).
- **Frontend:** `cd web; bun x tsc --noEmit` passed on 2026-12-10 after UI changes (`bun run build` was last verified 2026-12-08).
- **Supabase:** migration applied/fixed; `/health` on 2026-12-10 reports `status=ok`, `db=true`, `storage=true`, `bucket=knowledge`, `auth_required=true`, `last_error=null`. Signed-in chat/history requires auth.
- **Auth enforcement:** root `.env` has `SUPABASE_AUTH_REQUIRED=1`; unauthenticated chat fails by design.
- **Knowledge upload:** uploads persist metadata/chunks and the file in the `knowledge` bucket (bucket auto-created on first upload). Signed-in doc management lists `SQL-Manual-Full.txt` with 144 chunks (new chunking) and storage path `<user-id>/SQL-Manual-Full.txt`. Retrieval checks for INNER JOIN / GROUP BY / WHERE all return `SQL-Manual-Full.txt` as every top hit.
- **ML training:** DistilBERT intent model training completed (`models/intent-distilbert/`, `reports/intent-train.json`): 69 labels, train/eval/test 1891/212/531, eval acc 81.13% (macro F1 0.485), test acc 82.30% (macro F1 0.498). Comparable to TF-IDF baseline (82.1%); keep both for showcase/baseline-vs-ML comparison.
- **RAG baseline eval (captured):** `sentence-transformers/all-MiniLM-L6-v2` on current corpus — Recall@1 `0.7043`, Recall@3 `0.8738`, MRR `0.7997` (`reports/eval-rag-baseline.json`).
- **Intent TF-IDF eval (captured):** 82.1% accuracy (436/531), accepted precision 89.9% (`reports/eval-tfidf-baseline.json`).
- **PDF/OCR + guardrails (2026-12-07):** PDF upload supported (text extraction via `pypdf`, OCR fallback via `pypdfium2` + `rapidocr-onnxruntime`). Guardrails added: chat/upload rate limits, message/upload size caps, extracted-text/chunk caps, secret/prompt-injection refusal, and LLM safety prompt rules. Backend tests passed **55/55** after these changes.
- **RAG quality pass (2026-12-08):** chunking is now paragraph/sentence-aware with overlap (`max_chars=900`, `overlap_chars=180`) instead of hard mid-sentence cuts; local and Supabase retrieval rerank with lexical overlap (`0.82 * semantic + 0.18 * lexical + 0.08 source boost + 0.03 doc boost`); Supabase candidate pool widened before rerank; chat replies now include `chunk_id` and the UI shows a collapsible **Sources** panel with title/kind/score/chunk id. Added signed-in document management: list, reindex with current chunking, and delete (docs + storage + chunks). New RAG tests cover chunk boundaries, hybrid ranking, rerank dedupe.
- **Storage bucket fix (2026-12-08):** the `knowledge` Storage bucket did not exist, so earlier uploads recorded `knowledge_documents`/`rag_chunks` rows but no file in Storage. `upload_knowledge_file` now creates the bucket on demand, `supabase/migrations/20260608120000_storage_bucket.sql` creates it for fresh setups, and `scripts/reindex_knowledge.py` restores missing files from `data/` before reindexing.
- **Composer focus (2026-12-08):** after a reply (or error) completes, the chat textarea regains focus so the user can keep typing without clicking.
- **Code/query explanations (2026-12-08):** deterministic detection of pasted code/SQL routes to a dedicated code prompt (`src/code_explain.py` + `CODE_SYSTEM` in `src/llm.py`); language is inferred from fences/patterns; SQL gets a rule-based local clause explainer when the LLM is off/unavailable. Secret-exfiltration checks moved to `src/safety.py` so code that merely mentions `api_key`/`password` is not blocked. UI renders fenced code blocks with language labels and inline code in both user and assistant messages.
- **Knowledge cleanup (2026-12-08):** SQLi payload CSVs (`SQLiV3.csv`, `sqliv2.csv`, `sqli.csv`) were removed from the signed-in user's `knowledge_documents`/`rag_chunks`; `SQL-Manual-Full.txt` remains the SQL knowledge source. Existing chunks were indexed before the new chunking, so use the sidebar reindex button (or `scripts/reindex_knowledge.py`) to apply it.
- **Answer-quality pass (2026-12-08):** fixed the main causes of odd replies: the stale `TOPIC_FOCUS=...If context is missing, say so` instruction that made the model refuse answerable questions; `GROUNDED_SYSTEM` being used whenever RAG returned *any* chunk (so noisy OCR chunks forced a refusal) — matched notes are now authoritative and retrieved chunks are optional context with general-knowledge fallback; demo/marine/query-router intents no longer hijack general questions; and canned demo replies (“I'm here for questions about myself and this demo”, “great day to learn NLP”, fake office hours) were rewritten to be honest about what the bot can do. Reply formatting now preserves code indentation, keeps bullets/paragraphs, and closes an open code fence when truncating.
- **Conversation follow-up context (2026-12-10):** fixed follow-ups losing the previous topic. `api.py` now loads history before retrieval, uses a 20-message window (in-memory `ConversationStore` + Supabase history), and builds a context-aware retrieval query for short follow-up/pronoun messages by appending the last 2 user messages; long/specific questions and pasted code/SQL remain self-contained. `src/llm.py` prompt rules now explicitly require resolving follow-ups/pronouns, continuing the same topic unless the user clearly changes subject, and using earlier snippet context for code follow-ups. Fixed a missing `re` import in `api.py`.
- **UI (2026-12-10):** removed the small crystal ball from the top model pill and added a larger responsive hero crystal ball on the empty chat screen (`web/app/page.tsx`, `web/app/globals.css`).

## What was implemented in this phase

### 1) Matcher/reply quality (previous pass, still in codebase)
- WordNet synonym expansion for OOV query words (`src/semantics.py`), with offline-safe fallback.
- Unknown-content guard with configurable `CHATBOT_UNKNOWN_COVERAGE_FLOOR` (default `0.5`); curated topic CSV rows are treated as `priority=1` when the topic file is explicitly loaded, imported datasets as `priority=0` (guard bypass for imported noisy rows).
- Original-query score floor for patterns >= query length (prevents short generic pattern stealing).
- Reply humanization: anti-filler prompt rules in `src/llm.py` and `_humanize_reply()` cleanup; removed canned “Happy to help!” from `intents.json`.

### 2) UI / UX (Next.js, `web/`)
- Black ChatGPT-style interface with sidebar, thread, docked composer, suggestion cards, mobile drawer.
- `HoloMosaic` WebGL hero component (`web/components/HoloMosaic.tsx`) + shadcn/Tailwind v4 scaffolding.
- Client-side voice input (Web Speech API) and spoken replies (`speechSynthesis`) — no backend audio API, no keys.
- Listening experience / Crystalized Ball styling; voice-originated messages auto-speak replies only when speak toggle is on.
- Rich/markdown-light rendering for assistant replies.
- Auth UX split into separate pages: `web/app/login/page.tsx` and `web/app/signup/page.tsx`; sidebar shows sign-in/sign-up links or signed-in state/sign-out.
- Conversation history UI: loads signed-in conversations from API, restores messages when selected.
- Knowledge upload UI: signed-in sidebar upload for `.md/.txt/.csv/.pdf`, plus a document list with per-document reindex (applies current chunking) and delete.
- Assistant replies show a collapsible **Sources** panel (top hits with source/tag, kind, score, chunk id) whenever RAG context was used.
- App defocused from Marine Life branding/prompts/copy (`web/app/page.tsx`, `web/app/layout.tsx`, login/signup labels). Neutral prompts now used.
- Empty-state hero includes a large `CrystalizedBall` above the main prompt; the small top-pill orb was removed.

### 3) RAG (local + Supabase-aware)
- `src/rag.py`: local embedding index over intent responses and `knowledge/*.md|*.txt|*.csv|*.pdf`.
- CSV support added: `_csv_to_text()` converts rows to readable text (Q/A when columns look like intent data, otherwise field rows); used by knowledge loader and upload.
- Paragraph/sentence-aware chunking with overlap (`_chunk_text`, `_split_sentences`) so chunks start/end at natural boundaries instead of cutting mid-sentence.
- `embed_texts()` and `chunks` accessor added for Supabase chunk upsert.
- Hybrid reranking (`RagIndex._lexical_score`, `RagIndex.rerank_hits`): semantic score blended with lexical overlap, plus small source/doc boosts, with de-duplication. This keeps exact SQL keywords/identifiers competitive with fuzzy embedding matches.
- API `/chat` retrieves RAG context (Supabase pgvector when configured+signed-in user; local in-memory fallback) and passes it to LLM. Supabase hits are fetched wider (`top_k * 4`) then reranked to `RAG_TOP_K`.
- When LLM unavailable and intent misses, API can return best RAG chunk as `source="rag"`.
- Chat responses/history include `chunk_id`; frontend renders a Sources panel from `rag_hits`.
- Config: `RAG_ENABLED`, `RAG_MODEL` (default or fine-tuned local path), `RAG_KNOWLEDGE_DIR`, `RAG_TOP_K`, `RAG_MIN_SCORE`.

### 4) Supabase integration (DB + Auth + Storage + pgvector)
- Migration: `supabase/migrations/20260604120000_init_chat_rag.sql`
  - extensions: `pgcrypto`, `vector`
  - tables: `profiles`, `conversations`, `messages`, `knowledge_documents`, `rag_chunks`
  - RLS policies for user-owned rows
  - RPC: `match_rag_chunks(query_embedding, match_count, min_score, filter_user_id)`
  - fixed unique index for global/user chunk upserts (`chunk_id, coalesce(user_id,'00000000-...0000'::uuid)`)
- `src/supabase_store.py`: defensive optional store (falls back when not configured).
  - accepts `SUPABASE_DB_URL`/`DATABASE_URL`
  - accepts `SUPABASE_SERVICE_ROLE_KEY` or fallback `SUPABASE_SECRET_KEY`
  - auth token verification via Supabase client
  - conversation/message persistence
  - pgvector upsert/search
  - knowledge file upload to Storage bucket, knowledge_documents record, per-user doc chunk replace
  - conversation list + message history for UI restore
- `api.py`:
  - optional auth dependency (`get_current_user`), `SUPABASE_AUTH_REQUIRED` support
  - passes user token context to RAG/store operations
  - endpoints: `/health`, `/chat`, `/conversations`, `/conversations/{id}/messages`, `DELETE /conversations/{id}`, `/knowledge/upload`, `/knowledge/documents`, `POST /knowledge/documents/{id}/reindex`, `DELETE /knowledge/documents/{id}`
  - `/health` reports LLM, RAG, intent model, and Supabase status
- Frontend: `web/lib/supabase.ts` client, bearer token forwarded in API calls (`web/app/page.tsx`), separate auth pages.
- Env templates: `.env.example` (backend) and `web/.env.local` (frontend local config; not committed).

### 5) ML fine-tuning (showcase, implemented)
- **Intent classifier (supervised transformer fine-tune):**
  - `src/intent_model.py` — loads local HF sequence-classification model; predicts tag + confidence.
  - `scripts/train_intent_model.py` — trains on dataset patterns (stratified split), saves model/tokenizer/labels/metrics.
  - `src/chatbot.py` — optional `intent_model_path` backend (`INTENT_MODEL_PATH`, `INTENT_MODEL_THRESHOLD`); falls back to TF-IDF when unavailable.
  - `scripts/evaluate.py` — supports `--model-path` for baseline-vs-model comparison.
  - `api.py` health includes intent-model status.
- **RAG embeddings fine-tune (contrastive):**
  - `scripts/train_rag_embeddings.py` — builds (question, answer/passage) pairs from intents, fine-tunes bi-encoder with `MultipleNegativesRankingLoss`; reports Recall@1/3/MRR.
  - `scripts/evaluate_rag.py` — evaluates baseline/fine-tuned retrieval (`--baseline`, `--model`, `--json`).
  - `RAG_MODEL` can point to fine-tuned local model dir.
- **Not implemented:** option 3 (LoRA/QLoRA response generation fine-tuning).

### 6) PDF/OCR knowledge upload + guardrails
- `src/rag.py`: PDF support (`.pdf`) with text extraction (`pypdf`) and OCR fallback for scanned/image pages (`pypdfium2` + `RapidOCR` / `rapidocr-onnxruntime`); clear errors for encrypted/no-text PDFs.
- `api.py` upload path accepts PDF and returns safe errors when extraction/OCR fails.
- `web/app/page.tsx`: upload picker/label accepts `.pdf`; starter prompts changed to supported examples only.
- Guardrails in `api.py`: in-memory rate limiting (chat/upload), message length cap, upload size cap (10 MB), extracted-text cap, chunk cap, and refusal for prompt-injection/secret-exfiltration requests.
- Guardrails in `src/llm.py`: system prompts explicitly forbid revealing secrets/system prompts and instruct model to ignore instruction overrides in user/retrieved context.
- `requirements.txt`: added `pypdf`, `pypdfium2`, `rapidocr-onnxruntime`, `Pillow`.

### 7) Small fixes made during integration
- Supabase migration unique-index SQL fixed for expression index.
- `evaluate_rag.py` fixed for Python 3.14 dataclass import-via-spec issue by registering module in `sys.modules` before `exec_module`.
- `requirements.txt` updated (`sentence-transformers`, `supabase`, `psycopg[binary]`, `pgvector`, `python-multipart`, PDF/OCR deps).

### 8) Code / query explanations
- `src/code_explain.py` decides deterministically whether a message is a code/query explanation request (fenced blocks, SQL SELECT/write patterns, explain/review/fix verbs + code signals), avoiding prose false positives like "select the best option from the list".
- `detect_language()` infers the language from fence tags (` ```py `, ` ```js `, ` ```sql `, aliases) or language-specific patterns.
- `api.py` sets `intent=code_explain`, skips non-SQL RAG, and calls the LLM with `code_request=True`; `src/llm.py` uses a dedicated `CODE_SYSTEM` prompt (walk through clauses/control flow, flag risky statements, never invent output).
- `explain_sql_locally()` is a rule-based fallback: SQL clause order, JOIN semantics, aggregates, subqueries, execution order, and write-statement warnings — used when the LLM is disabled or fails.
- `src/safety.py` holds the secret/prompt-injection check so legitimate snippets containing names like `api_key` or `password = ...` are not refused.
- `web/app/page.tsx` renders fenced code as monospace blocks with a language label and inline backtick code; user messages use the same renderer. Starter prompts include a SQL walkthrough example.

## How the system works now

```text
Browser (Next.js) --(Bearer token when signed in)--> FastAPI /chat
  |                                                       |
  |                                                       +-- local intent match (TF-IDF or fine-tuned classifier)
  |                                                       +-- retrieve RAG context (Supabase pgvector or local embeddings)
  |                                                       +-- optional LLM phrasing (Groq/OpenAI/Gemini/Anthropic)
  |                                                       +-- persist conversation/messages to Supabase (when configured)
  |
  +-- Supabase Auth (sign in/up) via browser client
  +-- Knowledge upload -> /knowledge/upload -> Storage + knowledge_documents + rag_chunks embeddings
```

Design rule remains: local matcher decides intent; LLM phrases/teaches. RAG adds retrieved context.

## Important files added/changed (this phase)

| File | Purpose |
|---|---|
| `src/rag.py` | Local RAG index + CSV text extraction + embedding helper |
| `src/code_explain.py` | Deterministic code/SQL request detection, language guess, local SQL explainer |
| `src/safety.py` | Secret-exfiltration / prompt-injection request check |
| `src/supabase_store.py` | Supabase DB/Auth/Storage/pgvector helper |
| `src/intent_model.py` | Fine-tuned transformer intent classifier loader |
| `scripts/train_intent_model.py` | Train intent classifier |
| `scripts/train_rag_embeddings.py` | Fine-tune RAG embeddings |
| `scripts/evaluate_rag.py` | Evaluate RAG retrieval |
| `scripts/evaluate.py` | Intent eval (supports `--model-path`) |
| `scripts/reindex_knowledge.py` | Reindex a signed-in user's uploaded docs with current chunking |
| `api.py` | Auth, RAG, Supabase persistence, upload/history endpoints, health |
| `supabase/migrations/20260604120000_init_chat_rag.sql` | Supabase schema/RLS/RPC |
| `supabase/migrations/20260608120000_storage_bucket.sql` | Ensures the `knowledge` Storage bucket exists |
| `web/app/page.tsx` | Main chat UI, auth state, voice, history, upload |
| `web/app/login/page.tsx` | Separate login page |
| `web/app/signup/page.tsx` | Separate signup page |
| `web/lib/supabase.ts` | Supabase browser client |
| `web/lib/types.ts` | Frontend API types |
| `.env.example` | Backend env template |
| `web/.env.local` | Frontend local env (not committed) |
| `requirements.txt` | Python deps incl. RAG/Supabase/upload |

## Setup / run commands

Backend (project root, use venv):
```powershell
.\.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Frontend:
```powershell
cd web
bun install   # first run
bun run dev
```

Checks:
```powershell
.\.venv\Scripts\python -m unittest discover -s tests
cd web; bun x tsc --noEmit; bun run build
```

Reindex uploaded knowledge after chunking/dataset changes:
```powershell
.\.venv\Scripts\python scripts/reindex_knowledge.py --user-id <uuid> --dry-run
.\.venv\Scripts\python scripts/reindex_knowledge.py --user-id <uuid>
```

ML training/eval (manual):
```powershell
.\.venv\Scripts\python scripts/train_intent_model.py --output models/intent-distilbert --json reports/intent-train.json
.\.venv\Scripts\python scripts/evaluate.py --json reports/eval-tfidf-baseline.json
.\.venv\Scripts\python scripts/evaluate.py --model-path models/intent-distilbert --json reports/eval-intent-transformer.json
.\.venv\Scripts\python scripts/train_rag_embeddings.py --output models/rag-embedder --json reports/rag-train.json
.\.venv\Scripts\python scripts/evaluate_rag.py --baseline sentence-transformers/all-MiniLM-L6-v2 --model models/rag-embedder --json reports/eval-rag.json
```

## Env/config notes (names only)

Backend (`.env`): `LLM_PROVIDER`, provider keys/models, `TOPIC_NAME`, `TOPIC_FOCUS`, matcher thresholds, `RAG_*`, `INTENT_MODEL_PATH`, `INTENT_MODEL_THRESHOLD`, `SUPABASE_URL`, `SUPABASE_DB_URL`/`DATABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`/`SUPABASE_SECRET_KEY`, `SUPABASE_STORAGE_BUCKET`, `SUPABASE_AUTH_REQUIRED`.

Frontend (`web/.env.local`): `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY` (publishable/anon key only).

## Known limitations / next tasks

- **Restart required** after backend/frontend/env/code changes. If chat upload/RAG behaves oddly, confirm API was restarted and `/health` is healthy.
- **Auth is now expected to be enforced** (`SUPABASE_AUTH_REQUIRED=1` was set locally). Unauthenticated chat should fail by design; signed-in flow should be used.
- **Demo-only datasets are opt-in.** `data/topic_intents.csv` (legacy marine topic) and `data/kaggle_query_intents.csv` (image/wiki/scraper/search/router samples that reply with “route that to…” non-answers) are skipped by the default folder scan, so the live assistant answers general questions instead of returning marine/router canned replies. Load them explicitly with `CHATBOT_DATASETS` if you want the old demos.
- **Uploaded SQLiV3.csv is an SQL-injection payload dataset** (Sentence/Label), not SQL tutorial knowledge. RAG retrieval works, but content is not suitable for answering “what is SQL?”; use a real SQL reference/Q&A dataset for that.
- **Knowledge upload supports `.md/.txt/.csv/.pdf`**. PDF OCR is implemented for scanned/image pages, but quality depends on scan clarity; very poor scans may still extract little/no text. DOCX/web ingestion not implemented.
- **Fine-tuned intent model artifact exists** (`models/intent-distilbert/`, `reports/intent-train.json`) with test acc 82.30% (macro F1 0.498). It is only used at runtime when `INTENT_MODEL_PATH` is set.
- **SQLi/sqli payload CSVs are not knowledge**: they were removed from the signed-in user's `knowledge_documents`/`rag_chunks`. Do not re-upload them as SQL knowledge; `data/SQL-Manual-Full.txt` is the SQL reference source. (`data/*.csv` still exists locally for a classification demo if desired.)
- **Chunking changes apply to new/reindexed content only.** Existing Supabase chunks keep their old boundaries until reindexed via the sidebar button or `scripts/reindex_knowledge.py`.
- **Conversation memory in API process is still in-memory**; Supabase persistence exists, but runtime memory is not fully replaced.
- **RAG upload embedding uses local model at API runtime** (`sentence-transformers`); large models/downloads can be slow on first run.
- **Supabase SQL migration must be applied manually in Supabase SQL editor** (not auto-applied by app startup).

## Next practical steps

1. Restart API and web; verify `/health` shows expected auth/rag/supabase status.
2. Reindex existing uploaded docs so the new sentence/paragraph chunking applies (`python scripts/reindex_knowledge.py --user-id <uuid>` or the sidebar reindex button), then ask an SQL question and confirm the Sources panel points at `SQL-Manual-Full.txt`.
3. Test signed-in chat + history restore + knowledge upload end-to-end (including a scanned PDF).
4. For SQL Q&A, use SQL tutorial/reference docs (e.g. `SQL-Manual-Full.txt`), not SQLi payload CSVs.
5. Optionally enable fine-tuned intent model (`INTENT_MODEL_PATH=models/intent-distilbert`) and compare with TF-IDF report.
6. Commit code/docs changes (never commit `.env`, `web/.env.local`, secrets, or large generated model artifacts unless intended).
