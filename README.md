# SnapRAG

**Verified Reconstruction of Snapshot Memory for Long-Conversation Document QA**

SnapRAG is a retrieval-augmented question-answering system for long conversations about
PDF documents. When a conversation grows, older turns are compressed into small
*snapshots*. When that older information is needed again, SnapRAG rebuilds it from the
snapshot and **checks every rebuilt sentence against evidence** (the snapshot itself, the
document pages it points to, and the untouched original conversation). Only verified
memory is allowed into the prompt.

> compress → reconstruct later → verify against evidence → only then use

This repository holds both the working system and the research prototype behind a paper
in progress (field: NLP / information retrieval; RAG with long-term conversational memory).

---

## Contents

- [Why](#why)
- [System architecture](#system-architecture)
- [How it works](#how-it-works)
- [What is novel](#what-is-novel)
- [Project status](#project-status)
- [Preliminary results](#preliminary-results)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Running](#running)
- [API](#api)
- [Research settings](#research-settings)
- [Benchmark](#benchmark)
- [Data and privacy](#data-and-privacy)

---

## Why

In long conversations, early information is either **lost** (pushed out of the context
window) or **distorted** once compressed: summaries drop numbers and entity names, and
expanding them again invites hallucination. Existing conversation-memory systems put
compressed memory straight back into the prompt without checking it.

SnapRAG keeps old turns in two forms:

| Form | What it holds | Properties |
|---|---|---|
| **Cold archive** | every turn, verbatim | append-only, never rewritten |
| **Hot snapshot** | facts, entities, decisions, open questions, with document/page anchors | small, lossy, immutable, hash-chained |

## System architecture

The current system includes the Next.js web app, FastAPI RAG service, per-user document
and conversation storage, and the research memory pipeline. The end-to-end component
diagram, implementation map, metric definitions, latest persisted benchmark results, and
known evidence gaps are documented in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Benchmark result history is in
[`SnapRAG_Benchmark_Results.md`](SnapRAG_Benchmark_Results.md).

---

## How it works

```
Every question
  ├─ side by side
  │    Document retrieval   query plan → dense (Qdrant) + BM25 → RRF → cross-encoder rerank
  │                         → full parent pages of the top hits + a one-line-per-page overview
  │    Memory recall        (inside a chat) conversation state + similar snapshots → reconstruct
  │                         → verify → keep verified sentences, within λ(t) × 600 tokens
  ├─ Answer                 generated from documents + memory (+ the turns not yet in a snapshot)
  ├─ Check (AB-RAG)         answer verification → confidence from three signals
  │    ≥ 0.80 return · below it read the next batch of passages while the intent's budget lasts
  │    the best attempt is returned with its honest confidence
  └─ Record                 turn appended to the chat log (the cold archive)

After every turn (background task)
  ├─ Context Quality Monitor
  │     CIS = 0.35·grounding + 0.25·headroom + 0.25·coherence − 0.15·contradiction
  │     take a snapshot if headroom < 0.20 or CIS < 0.55
  ├─ Snapshot engine
  │     LLM extracts facts / user statements / entities / decisions / open questions from the
  │     un-snapshotted turns; code adds "asked at turn N" and the page anchors
  │     → state_hash (sha256), chained via prev_hash → written once + indexed in Qdrant
  └─ Memory updater
        decisions, user statements and open questions of every new snapshot are checked against
        the user's own messages, consolidated (a new value replaces the old one, an answered
        question closes) and saved as a new version of the conversation state + a hand-off document
```

### Adaptive budgeted retrieval (AB-RAG)

A fixed top-k wastes work on easy questions and starves hard ones. Following the AB-RAG idea
(adaptive retrieval effort under a budget, see the paper in `SNAPRAG_PLAN.md`), the first batch
of passages is answered and scored, and more passages are read only while the score is below
the threshold and budget remains:

```
confidence = 0.50·S1 + 0.25·S2 + 0.25·S3
  S1  model certainty         the checker's confidence (no token probabilities from the gateway: a proxy)
  S2  answer-evidence match   cosine of the answer to its closest evidence text
  S3  reranker-score spread   std of the reranker scores of the passages read
```

An answer the checker does not support is capped below the threshold. What this adds: the first
batch and the budget follow the **intent** of the question (a definition gets 3 passages and 1 extra
batch, a summary 8 and 3); the evidence pool includes the **verified conversation memory**, and a
question about the chat itself never goes back to the documents; the next batch is free (the same
ranking read deeper) until the ranking is used up, and only then a fresh, wider search runs, aimed
by what the checker could not find. Weights and threshold are uncalibrated defaults; the benchmark's
`full_fixed_k` variant (no extra batches) is the fixed-k ablation.

### Conversation state and hand-off

What the user says about their own task ("my deadline is 15 November", "skip sections 32 and 33")
is in no document and tiny, so it does not compete with document facts for a snapshot slot. It is
kept as a consolidated **conversation state**: every item was checked against the user's own
messages when written, the LLM only points at which old items a new one replaces (it never
rewrites text), and every update appends a version to `state.jsonl`. The state is shown on every
turn. A chat idle for more than 30 minutes is a resumed session: its first turn also gets the
**hand-off** document (state, last question, recent topics, key entities), which
`GET /chats/{id}/handoff` returns too.

### Verified reconstruction (the core method)

```
snapshot + the document pages it is anchored to
   └─► LLM rebuilds short, self-contained sentences
          └─► each sentence is checked, in order:
                 1. stated by the snapshot facts or the anchored pages?   → keep
                 2. otherwise stated by the cold archive (original turns)? → keep
                 3. otherwise                                             → drop
```

If the checking step itself fails, nothing counts as verified.

### Memory weight

```
λ(t) = sigmoid(β · (t − θ)),  β = 0.08, θ = 8     (t = turn number)
λ(1) = 0.36   λ(8) = 0.50   λ(20) = 0.72   λ(50) = 0.97
```

λ controls how much verified memory may enter the prompt. The document context is never
reduced.

### Indexing

PDF text is extracted with PyMuPDF; image-only pages go through Tesseract OCR. Documents are split into parent (3000 chars) and child (800 chars) chunks,
embedded with `BAAI/bge-small-en-v1.5`, and stored in Qdrant and a BM25 index.

---

## What is novel

| Contribution | Status |
|---|---|
| **C1. Verified reconstruction** of compressed memory against snapshot, document evidence and an immutable archive | implemented |
| **C2. Quality-based snapshot trigger (CIS)** and a turn-aware memory weight (λ) | implemented |
| **C4. Intent- and memory-aware adaptive budgeted retrieval** (AB-RAG signals, intent budgets, verified memory as evidence) | implemented; unvalidated |
| **C3. Long document-QA conversation benchmark** (100 turns, page citations) | harness, dataset spec and scoring done; results pending |

Hybrid retrieval, hash chains and immutability are supporting design, and AB-RAG's confidence-gated
stopping is the cited prior work that C4 builds on, not a claimed contribution (see also LCM,
ChronoMem, Cognis, CRAG, Self-RAG). None of the novelty claims has had a full literature check yet. The full plan,
related work and paper outline are in [`SNAPRAG_PLAN.md`](SNAPRAG_PLAN.md).

---

## Project status

| Phase | Work | Status |
|---|---|---|
| 0 | Cleanup, shared retrieval core, LangSmith tracing | done |
| 1 | Chat sessions; append-only log as the cold archive | done |
| 2 | Context Quality Monitor (CIS) + snapshot engine | done |
| 2b | Verified reconstruction + ablation benchmark | done |
| 3 | Memory recall during answering (λ-weighted fusion) | done |
| 4 | Adaptive budgeted retrieval: confidence signals, intent budgets, deeper batches | done |
| 5 | Conversation state (memory updater) + session hand-off | done |
| 6 | Long-conversation benchmark harness: baselines, ladder, ablations, scoring | done; full runs pending |
| 7 | Automated tests (no network needed) | done |
| 8 | Next.js web app, owner-scoped service calls, and local ObjectStore abstraction | implemented; hosted R2 and operational metrics export remain future work |

---

## Preliminary results

Small demonstrations on one 12-page lab report. They show the pipeline works; they are
**not** the paper's evaluation.

**Memory on vs off** (7-turn chat; the probe asks at turn 8 about a decision the user made
at turn 3, which is no longer in the recent history and is not in the PDF):

| Question | Memory ON | Memory OFF |
|---|---|---|
| Which routers did I say my report will describe? | correct (Router-0 and Router-2) | "Insufficient information found." |
| Which router will I skip in my report? | correct (Router-1) | "Insufficient information found." |
| What default gateway does PC5 use? | correct (30.30.30.0) | wrong value copied from a misread page |

**Reconstruction ablation** (5 turns, 5 probes, scored by a separate judge model): every
mode reached 0% hallucination and 100% fact recall. At only 1.5× compression the snapshot
is almost lossless, so this demo cannot separate the modes. The real comparison needs long
conversations at higher compression (Phase 6).

---

## Repository layout

```
.
├── frontend/                    Next.js web app (App Router, TypeScript, Tailwind, shadcn/ui)
│   ├── app/                     pages: (marketing) landing, (auth), (dashboard) chat/library/..., api/
│   ├── components/              chat, sidebar (app), documents, memory, settings, usage, ui
│   ├── lib/ services/ hooks/    server helpers, the FastAPI client (services/rag.ts), browser API client
│   ├── prisma/                  PostgreSQL schema + migrations
│   └── proxy.ts                 optimistic redirect for signed-out visitors
├── docker-compose.yml           PostgreSQL (and, with --profile infra, Qdrant + Redis)
├── .env.example                 every environment variable, with placeholders
├── legacy/streamlit_app.py      the original Streamlit UI, kept until the web app is signed off
├── rag-service/                 FastAPI backend (port 8001)
│   ├── main.py                  app entry point
│   ├── dev_token.py             prints a development access token
│   ├── app/
│   │   ├── api/routes/          query, upload, chats, auth
│   │   ├── core/                settings, auth, startup
│   │   ├── cache/               Redis answer + embedding caches (fail-open)
│   │   ├── prompts/             generation, snapshot, reconstruction
│   │   ├── repositories/        Qdrant access
│   │   └── services/            retrieval, generation, sessions, memory (see below)
│   ├── tests/                   pytest suite (no network, models or services needed)
│   └── benchmarks/              longconv/ (long-conversation benchmark), reconstruction_eval,
│                                retrieval_eval, grounding_check + saved results
└── SNAPRAG_PLAN.md              research plan, related work, paper outline
```

Memory-related services:

| File | Role |
|---|---|
| `session_store.py` | chats as append-only JSONL (the cold archive) |
| `context_monitor.py` | CIS signals and the snapshot trigger |
| `snapshot_engine.py` | facet extraction, anchors, hashing; runs after each turn |
| `snapshot_store.py` | snapshot files, CIS log, snapshot index |
| `reconstruction.py` | reconstruct + verification cascade; ablation modes |
| `memory_retriever.py` | λ weight, snapshot recall, fusion with document context |
| `memory_state.py` | conversation state (memory updater), hand-off document |
| `history.py` | the turns shown to the LLM (last turns + those not yet in a snapshot) |
| `abrag.py` | AB-RAG: the three confidence signals and the extra-batch loop |
| `answering.py` | generate + check one attempt (shared by batch and streaming) |

---

## Setup

Requirements:

- Python 3.10+
- Docker (for Redis and Qdrant)
- An OpenAI-compatible Chat Completions endpoint (the benchmark needs a paid model, see
  `SNAPRAG_PLAN.md`).
- Optional: [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), for image-only PDF pages

The Dev Container installs the backend and frontend dependencies, then starts Next.js on
port 3000 and FastAPI on port 8001. Configure `.env` and start PostgreSQL separately as
described below.

### 1. Install

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r rag-service\requirements.txt
```

On macOS/Linux use `venv/bin/` instead of `.\venv\Scripts\`.

### 2. Start Redis and Qdrant

```powershell
docker run -d --name snaprag-redis  -p 6379:6379 redis
docker run -d --name snaprag-qdrant -p 6333:6333 -v snaprag-qdrant:/qdrant/storage qdrant/qdrant
```

The volume keeps indexed documents if the Qdrant container is ever removed. Afterwards,
`docker start snaprag-redis snaprag-qdrant` is enough.

### 3. Create `.env` in the project root

```ini
# Required
JWT_SECRET_KEY=change-me-to-a-long-random-string
LLM_GATEWAY_URL=http://localhost:8006/v1
LLM_GATEWAY_TOKEN=your-gateway-or-api-token

# Local services (the defaults are Docker hostnames)
QDRANT_HOST=localhost
REDIS_HOST=localhost

# Optional
LLM_MODEL=gemini-3.5-flash-lite
LLM_REASONING_EFFORT=low
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=snaprag
```

`.env` is git-ignored. Never commit real keys. `.env.example` lists every variable.

### Hosted services (Neon, Qdrant Cloud, Upstash)

Each service is chosen by its variables; leave the hosted ones empty to use the local one.
Nothing in `docker-compose.yml` is required when all three are hosted.

**Neon (PostgreSQL)**: in the Neon console open *Connect* and copy both strings into
`frontend/.env` and `frontend/.env.local`. `DATABASE_URL` is the pooled one (host contains
`-pooler`) with `?sslmode=require&pgbouncer=true&connect_timeout=15`; `DIRECT_URL` is the
direct one (no `-pooler`) with `?sslmode=require`. Migrations go over `DIRECT_URL` because
PgBouncer cannot run them:

```powershell
cd frontend
npx prisma migrate deploy      # apply the existing migrations (production / hosted)
npx prisma migrate dev         # only when you change schema.prisma locally
```

**Qdrant Cloud**: create a cluster, then set `QDRANT_URL=https://<cluster>:6333` and
`QDRANT_API_KEY` in the root `.env`. When `QDRANT_URL` is empty, `QDRANT_HOST`/`QDRANT_PORT`
are used.

**Upstash Redis**: copy the `rediss://` URL (TLS) into `REDIS_URL`. When it is empty,
`REDIS_HOST`/`REDIS_PORT`/`REDIS_DB` are used. The cache is optional: if Redis is down the
service skips it (fail-open). A Redis shared with another project is safe: every key starts
with `REDIS_KEY_PREFIX` (default `snaprag:`), clearing the answer cache deletes only
`snaprag:answer_cache:*`, and nothing runs `FLUSHDB`/`FLUSHALL`. Upstash has a single
database, so `REDIS_DB` does not apply to it.

**Documents belong to a user.** A document is identified by (owner, filename): two users can each
upload a `report.pdf`. Every vector carries an `owner_key`, every Qdrant operation filters on it,
and the registry, BM25 index, stored PDF and answer cache are keyed by it too. Data written before
this change (no `owner_key`) is not visible to the app; it is left untouched on disk and in Qdrant
until it is migrated, and the old `document_registry.json` is no longer read (the registry now
lives in `document_registry_v2.json`).

**Storage.** Everything the service persists to files goes through one `ObjectStore` interface
(`rag-service/app/storage/`): PDFs, BM25 indexes, the document registry, chat logs, memory snapshots
and guest counters. The only backend today is a local folder (`STORAGE_BACKEND=local`);
Cloudflare R2 is **not** implemented or activated. Snapshots are written create-only and checked
against their hash chain; chat logs are append-only with event ids so a retry never duplicates a
turn; a failing store is reported (HTTP 503), never read as an empty conversation. Data from before
owner scoping is left untouched and unreachable; `python -m app.tools.legacy_preview` lists it
(read-only) and flags records whose owner is unknown. See [docs/STORAGE.md](docs/STORAGE.md).

Vectors are not migrated between Qdrant instances: documents must be uploaded again after
pointing at a new cluster. Cached keys written before the prefix existed (`answer_cache:*`,
`embedding:*`) are no longer read; they expire or can be removed by hand.

---

## Web app (Next.js)

The web app replaces the Streamlit UI. Next.js owns accounts, conversations, messages,
settings and document metadata (PostgreSQL via Prisma); the FastAPI service stays the
only place that does retrieval, generation, verification and memory.

```
Browser ──► Next.js :3000 ──► PostgreSQL        users, conversations, messages,
              │                                  documents, settings, feedback
              │  server-side only: a 5-minute JWT (sub = user id)
              ▼
            FastAPI :8001 ──► Qdrant (vectors)   unchanged RAG + memory engine
                          └─► Redis (cache)
```

Two things to know:

- **One source of truth per thing.** PostgreSQL holds what the UI shows. The service keeps
  its own append-only turn log and snapshot files because the memory engine needs them;
  `Conversation.backendChatId` links the two. Editing or regenerating a message changes
  the UI history, but the service's log is append-only by design, so the earlier turn
  stays in its record.
- **Isolation.** Next.js mints the service token on the server, with the signed-in user's
  id, so the service's per-user document and chat isolation applies. Both query endpoints
  require an active document registered to that user; a missing or stale selection is
  rejected rather than starting an all-documents search.

### 1. Database

```powershell
copy .env.example .env          # then fill it in (see below)
docker compose up -d postgres   # PostgreSQL on localhost:5433
```

### 2. Frontend environment

Copy `frontend/.env.example` to `frontend/.env.local` and fill it in. The Prisma CLI reads
only `frontend/.env`, so put `DATABASE_URL` and `DIRECT_URL` there too.

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Runtime Postgres connection (Neon: the pooled string) |
| `DIRECT_URL` | Used only by `prisma migrate` (Neon: the direct string; local: same as `DATABASE_URL`) |
| `SESSION_SECRET` | Signs the login cookie, 32+ chars, different from `JWT_SECRET_KEY` |
| `JWT_SECRET_KEY`, `JWT_ALGORITHM` | Must equal the root `.env` values |
| `RAG_SERVICE_URL` | FastAPI base URL, called server-side only |
| `APP_URL` | Public base URL for password-reset links; required in production |
| `NEXT_PUBLIC_APP_NAME` | The only variable sent to the browser |

Generate secrets with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Everything except `NEXT_PUBLIC_APP_NAME` stays on the server.

### 3. Run

```powershell
cd frontend
npm ci
npx prisma migrate deploy        # create the tables (uses DIRECT_URL)
npm run dev                      # http://localhost:3000 (Next picks the next free port if it is taken)
```

Start the backend (below) on port 8001 in another terminal. Sign up, upload a PDF in the
Library (or with the paperclip in the chat), and ask.

Pages: `/` landing, `/login`, `/signup`, `/forgot-password`, `/chat`, `/library`,
`/history`, `/memory`, `/settings`, `/usage`.

Password reset has no email provider yet: the link is written to the Next.js server log
and, outside production only, shown on the page.

---

## Running

Start the LLM endpoint first, then the services below, each in its own terminal.

**Backend** (port 8001 for the web app; any port works if you set `RAG_SERVICE_URL`):

```powershell
cd rag-service
..\venv\Scripts\uvicorn.exe main:app --port 8001 --reload
```

Run only one backend at a time. Two on the same port serve requests unpredictably.

Get an access token (there is no login endpoint) and call the API:

```powershell
cd rag-service
..\venv\Scripts\python.exe dev_token.py
```

Upload a PDF with `POST /upload`, start a chat with `POST /chats`, then ask with
`POST /query` or `POST /query/stream` and a `chat_id`. Each conversation is a chat:
follow-ups use recent history, and older turns are compressed into snapshots and
recalled as verified memory.

### Demo limits

Guest sessions are limited by the backend (not just the UI), so a public demo can't run
up LLM costs:

| Limit | Default | Setting |
|---|---|---|
| Questions per guest | 7 | `GUEST_QUERY_LIMIT` |
| PDF uploads per guest | 2 | `GUEST_UPLOAD_LIMIT` |
| Pages per guest PDF | 40 | `GUEST_MAX_PAGES` |
| New guest sessions per visitor (IP) per day | 3 | `GUEST_SESSIONS_PER_IP` |
| Guest token lifetime | 24 h | `GUEST_TOKEN_HOURS` |

A question or upload that fails is not counted. Every user, guest or not, sees only the
PDFs they uploaded. Set `GUEST_ACCESS_ENABLED=false` to turn guest access off.

---

## API

All endpoints except `GET /` and `POST /auth/guest` need `Authorization: Bearer <token>`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | health check |
| POST | `/auth/guest` | start a limited demo session, returns a guest token |
| GET | `/auth/usage` | the caller's remaining demo allowance |
| POST | `/upload` | upload and index a PDF (max 50 MB) |
| GET | `/documents` | list the caller's documents and their active one |
| POST | `/documents/active/{name}` | set the active document |
| GET | `/documents/active` | get the active document |
| POST | `/query` | answer a question (JSON) |
| POST | `/query/stream` | answer with server-sent events: `step`, `citations`, `token`, `verification`, `revised`, `error`, `done` (a `revised` event replaces the streamed answer) |
| POST | `/chats` | start a chat, returns `chat_id` |
| GET | `/chats` | list the caller's chats |
| GET | `/chats/{id}/messages` | the chat's recorded turns |
| GET | `/chats/{id}/memory` | the chat's CIS log, snapshots and conversation state |
| GET | `/chats/{id}/handoff` | where the conversation stands (resume document) |
| DELETE | `/chats/{id}` | delete a chat: turn log, snapshots, CIS log, conversation state *(added for the web app)* |
| GET | `/documents/{name}/file` | the stored PDF, owner only, for preview *(added)* |
| DELETE | `/documents/{name}` | remove a document: registry entry, vectors, BM25 index, PDF; owner only *(added)* |

The `citations` event of `/query/stream` (and `revised`) also carries `sources`: the
retrieved passages with their text and vector/BM25/rerank scores *(added; clients that
only read `citations` are unaffected)*. `CORS_ORIGINS` (comma separated) sets the origins
allowed to call the service from a browser.

Query body: `{"question": "...", "chat_id": "<optional>"}`. Without `chat_id` nothing is
stored and no memory is used. With it, the `/query` response includes `retrieved_memory`
(λ, recalled snapshots, verified sentences and their sources).

---

## Research settings

All are environment variables (see `rag-service/app/core/config.py`):

| Setting | Default | Meaning |
|---|---|---|
| `CQM_W_GROUNDING` / `_TOKEN` / `_COHERENCE` / `_CONTRADICTION` | 0.35 / 0.25 / 0.25 / 0.15 | CIS weights |
| `CQM_TRIGGER_HEADROOM` | 0.20 | snapshot when less headroom remains |
| `CQM_TRIGGER_CIS` | 0.55 | snapshot when CIS falls below |
| `MEMORY_BUDGET_TOKENS` | 2000 | raw-conversation budget behind "headroom" |
| `SNAPSHOT_EXEMPLARS` | 3 | earlier snapshots shown to the extractor (0 = off) |
| `LAMBDA_BETA` / `LAMBDA_THETA` | 0.08 / 8 | memory-weight curve |
| `LAMBDA_FIXED` | unset | constant λ instead of the curve (ablation) |
| `MEMORY_CONTEXT_TOKENS` | 600 | memory budget at λ = 1 |
| `SMS_TOP_K` / `SMS_MIN_SIMILARITY` | 3 / 0.5 | snapshots recalled per question |
| `MEMORY_RECALL_MODE` | `archive` | `off` (no-memory baseline), `state` (conversation state only) or `snapshot`, `evidence`, `verify`, `archive` |
| `MEMORY_STATE_ENABLED` | true | show the conversation state on every turn |
| `STATE_MAX_TOKENS` / `HANDOFF_MAX_TOKENS` / `SESSION_GAP_SECONDS` | 300 / 600 / 1800 | state block size, hand-off size, idle time that makes a session "resumed" |
| `HISTORY_TURNS` / `HISTORY_MAX_TOKENS` / `HISTORY_ANSWER_CHARS` | 3 / 1500 / 800 | last turns always shown; turns after the newest snapshot are added up to the token budget; answers are shortened |
| `STOP_CONFIDENCE` / `MAX_EXTRA_BATCHES` | 0.80 / 3 | AB-RAG threshold; cap on extra batches (0 = fixed-k RAG). The per-intent budget is in `query_router.py` |
| `CONF_W_MODEL` / `CONF_W_SIMILARITY` / `CONF_W_SPREAD` | 0.50 / 0.25 / 0.25 | weights of the three confidence signals |
| `CQM_FIXED_INTERVAL` / `CQM_CHECK_CONTRADICTION` | 0 / true | ablation: snapshot every N turns; the per-turn contradiction call |
| `MEMORY_ROOT` | unset | keep chats and memory elsewhere than `STORAGE_DIR` (benchmarks use a temp folder) |
| `RECONSTRUCTION_MODEL` | `LLM_MODEL` | model that rebuilds and verifies memory |
| `LLM_MAX_RETRIES` / `LLM_REQUESTS_PER_MINUTE` | 6 / 0 | retries with backoff on 429, 5xx and connection errors; client-side cap on requests a minute (0 = none) |
| `FOLLOWUPS_ENABLED` | false | opt in to suggested follow-up questions (one extra LLM call; current web clients do not display them) |

---

## Benchmark

The reconstruction ablation runs the four modes (`snapshot → evidence → verify → archive`)
and scores them with a separate judge model:

```powershell
cd rag-service
..\venv\Scripts\python.exe -m benchmarks.reconstruction_eval --demo
```

`--demo` builds a short chat in temporary storage, so real chats are never touched. To
evaluate an existing chat that already has a snapshot:

```powershell
..\venv\Scripts\python.exe -m benchmarks.reconstruction_eval --user dev-user --chat <chat_id> --question "..."
```

| Metric | Definition |
|---|---|
| Hallucination rate | returned sentences that neither the archive nor the anchored pages support, divided by returned sentences |
| Fact recall | reference facts from the archive that the memory states, divided by reference facts |
| Memory tokens | size of the memory that would enter the prompt |
| Compression | snapshot source tokens divided by snapshot tokens |

Results are saved as JSON in `rag-service/benchmarks/results/`. Expect rate-limit pauses on
free LLM tiers; the script waits and retries.

### Long-conversation benchmark (SnapRAG-LongConv)

A scripted 100-turn conversation about the torts book: document questions fill the context, the
user plants 14 facts about their own coursework (a deadline, a scope, a correction, ...), and 24
probes later ask for them at four distances (near, mid, far, very far), plus questions whose right
answer is "you have not told me" and traps built on a similar case. Scoring is by regular
expression, so it is the same on every run. Variants (`--list`): the baselines `no_memory`,
`full_history` and `summary_buffer`; the reconstruction ladder `snapshot` → `evidence` → `verify`
→ `archive`; `state_only` and `full`; and ablations of `full` (fixed λ, no exemplars, fixed
snapshot interval, fixed-k retrieval). Output: accuracy with bootstrap intervals by kind and
distance, memory loss (near minus very far), prompt tokens, LLM calls and seconds per turn,
document page-hit rate, and paired differences against `no_memory`.

```powershell
cd rag-service
..\venv\Scripts\python.exe -m benchmarks.longconv.run --dry-run                # checks the harness, no services
..\venv\Scripts\python.exe -m benchmarks.longconv.run --variants full,no_memory --turns 80
..\venv\Scripts\python.exe -m benchmarks.longconv.run --variants main --turns 100 --repeats 3 --pause 2
```

Use at least 80 turns. A run costs roughly `turns × 5` LLM calls per variant plus memory upkeep;
it saves after every variant and `--resume <file>` continues an interrupted run. LCM, Mem0, A-MEM
and LLMLingua are not included: they are separate systems and are not re-implemented here.

### Architecture comparison on a second document (`benchmarks/docqa`)

75 questions on the novel *A Suitable Boy* (scanned, 483 pages), written by reading the book:
single facts, numbers, lists, multi-page questions that need facts from several chapters,
inference, and nine unanswerable or false-premise questions. Every question lists the facts an
answer needs (patterns, no LLM judge) and the pages that hold them; `validate.py` checks the
patterns against the PDF. Fourteen architectures answer the same questions over the same index and
the same LLM: no retrieval, dense, BM25, hybrid, hybrid + cross-encoder (5 and 10 pages), simplified
re-implementations of published methods (HyDE, CRAG, Self-RAG prompted, IRCoT, Adaptive-RAG, AB-RAG;
not the authors' trained models or code), SnapRAG without extra batches and SnapRAG with AB-RAG.

```powershell
cd rag-service
..\venv\Scripts\python.exe -m benchmarks.docqa.validate                    # dataset against the PDF
..\venv\Scripts\python.exe -m benchmarks.docqa.run --retrieval-only        # no LLM: retrieval metrics
..\venv\Scripts\python.exe -m benchmarks.docqa.run --workers 4             # everything, with the LLM
..\venv\Scripts\python.exe -m benchmarks.docqa.report benchmarks\results\docqa_<time>.json
```

The run writes a results file and a Markdown report (accuracy with 95% intervals, retrieval
quality, cost, accuracy by question type, paired differences against SnapRAG, the questions
SnapRAG got wrong). `--resume <file>` continues an interrupted run. The document must be
uploaded (indexed) first.

The backend and test dependencies live in `requirements.txt` and `requirements-dev.txt`.
Install `requirements-benchmark.txt` only when exporting optional benchmark PDFs; it adds
ReportLab without making it part of normal backend or test installs.

### The evidence for the paper, step by step

| Question | Command (from `rag-service/`) |
|---|---|
| Does memory help over a long conversation? | `python -m benchmarks.longconv.run --variants full,no_memory,... --turns 80 --keep-chats benchmarks/results/chats --out benchmarks/results/longconv_part1.json`, then `python -m benchmarks.longconv.final_report <files>` |
| Does verification cut unsupported claims? | `python -m benchmarks.longconv.ladder --chats benchmarks/results/chats --variant full` |
| How often is the verifier wrong? | `python -m benchmarks.verifier_audit sample benchmarks/results/ladder_full.json --out audit_sheet.json`, label `supported_by_sources`, then `... score audit_sheet.json` |
| Is the AB-RAG confidence calibrated? | run `snaprag_calib` in the document-QA run, then `python -m benchmarks.docqa.calibrate <results> --test-from <sample results>` |
| Everything in one file | `python -m benchmarks.assemble_results` writes `SnapRAG_Benchmark_Results.md/.pdf` and `SnapRAG_Benchmark_Tables.tex` |

Both benchmarks record provider-reported tokens, seconds with and without the request-rate wait, the git commit, the seed and the
date. On the free Gemini tier set `LLM_REQUESTS_PER_MINUTE` (15 a minute per model is the limit; use a little less). The paper draft,
its figures and its appendix are in `paper/` (`main.tex`, `make_figures.py`, `build_appendix.py`, `status.md`, `novelty_check.md`).

### Tests

```powershell
..\venv\Scripts\pip.exe install -r rag-service\requirements-dev.txt
cd rag-service
..\venv\Scripts\python.exe -m pytest
```

The suite needs no network, model or service: the LLM, embeddings and Qdrant are scripted stand-ins.

### Document-QA retrieval check

A long multi-part question is split by one planner call into short topic queries; each runs
dense + BM25 + RRF + rerank on its own, and the rankings are merged round-robin so every topic
reaches the LLM. `retrieval_eval.py` checks, for five hard questions on a 717-page torts book,
that the context holds a page from every section the question needs. It makes one call per
question, or none with `--no-llm`:

```powershell
..env\Scripts\python.exe benchmarks/retrieval_eval.py --no-llm
..env\Scripts\python.exe benchmarks/grounding_check.py res-ipsa-loquitur
```

`grounding_check.py` answers a question end to end and checks that every case name and
`(PDF p. N)` citation in the answer occurs in the context the LLM was given.

---

## Data and privacy

- Uploaded PDFs, indexes, chats, snapshots and logs live in `rag-service/storage/`
  (git-ignored).
- Questions, document passages and page images are sent to the configured LLM provider.
- With `LANGSMITH_TRACING=true`, prompts and retrieved chunks are also sent to LangSmith.
