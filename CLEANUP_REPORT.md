# SnapRAG cleanup report

> Follow-up tenant/stream validation and its targeted fixes are recorded in
> [POST_CLEANUP_VERIFICATION.md](./POST_CLEANUP_VERIFICATION.md); its test totals supersede
> the point-in-time validation counts below.

## Baseline and scope

- The cleanup started from a clean worktree with 279 tracked files.
- Baseline backend suite: 341 tests passed; the project virtual environment reported no
  broken requirements.
- The cleanup focused on query orchestration, follow-up generation cost, dependency
  separation, Dev Container setup, and related documentation.
- Snapshot integrity, CIS decisions, turn-aware memory budgeting, verified reconstruction,
  citation provenance, retrieval ranking, AB-RAG scoring, and tenant ownership logic were
  not simplified or retuned.

## Files changed, removed, and retained

| Action | Files | Reason |
|---|---|---|
| Added | `rag-service/app/services/query_context.py` | One shared, owner-scoped parallel retrieval and optional memory-recall entry point for batch and streaming requests. |
| Added | `rag-service/app/services/query_stream.py` | Replaces the graph-based stream with a worker, thread-safe event queue, and direct SSE event generation. |
| Removed | `rag-service/app/services/query_graph.py` | Its only application caller was the streaming API route; tests and imports were updated. The replacement preserves retrieval progress, citations, tokens, verification, revised answers, and errors without a graph dependency. |
| Added | `rag-service/requirements-benchmark.txt` | Keeps optional ReportLab PDF export out of normal backend/test installs. |
| Updated | `rag-service/app/services/query_service.py`, `answering.py`, `abrag.py`, `app/core/config.py` | Share retrieval setup, avoid speculative-attempt follow-up calls, and make follow-ups opt-in. |
| Updated | API route and query tests | Point to the new stream service and cover preserved response/event behavior. |
| Updated | `rag-service/requirements.txt`, `requirements-dev.txt` | Remove LangGraph, move optional ReportLab to the benchmark extra, and declare SciPy for statistical benchmark tests. |
| Updated | `.devcontainer/devcontainer.json` | Configure Node and Python, install frontend/backend dependencies, start Next.js and FastAPI, and forward ports 3000/8001. |
| Updated | `README.md`, `docs/ARCHITECTURE.md` | Document the shared query context, graph-free streaming, dependency setup, and current Dev Container behavior. |

No datasets, raw benchmark results, paper outputs, or research fixtures were deleted. The
tracked `PROJECT_ALL_IN_ONE.txt` snapshot and legacy Streamlit UI were retained: neither was
proven safe to remove as a user-facing archive/legacy entry point, and the Streamlit app is
explicitly marked as retained until the web app is signed off.

## Architecture and behavior changes

### Query flow

Before:

```text
query_service.py: parallel retrieval + memory recall
query_graph.py: separate LangGraph retrieval/recall/generate/check flow
```

After:

```text
query_service.py ─┐
                  ├─► query_context.retrieve_context ─► parallel retrieval + optional recall
query_stream.py ──┘
                      └─► thread-safe progress queue ─► streamed tokens/check/revision events
```

The streaming path no longer depends on LangGraph. Batch and stream use the same
owner-scoped retrieval and memory orchestration. The stream still returns the established
event types and verifies the completed answer before optionally sending a confidence-gated
revision. `run_parallel` continues copying context variables into worker threads for
tracing and request metrics.

Follow-up questions now default to disabled because the current web clients do not display
them. When enabled, they are generated once for the winning answer, after AB-RAG has selected
it, rather than alongside an attempt that may be discarded. The cache key includes the
setting and its pipeline version was bumped, preventing older cached responses from
violating the new opt-in behavior. Response schema remains unchanged.

### Research and security safeguards

- No retrieval algorithm, weight, confidence threshold, snapshot rule, or memory budget was
  changed.
- No migration of documents, snapshots, or conversation state is required. Cache version
  5 makes prior response entries unreachable; they expire under the existing cache policy.
- The bounded tenant-isolation security review reported no concrete cross-user issue in the
  reviewed paths. Existing isolation tests still pass. This does not constitute a complete
  security audit.

## Dependencies and project shape

| Area | Before | After |
|---|---|---|
| Query streaming | LangGraph dependency and `query_graph.py` | `query_stream.py` plus shared `query_context.py`; no LangGraph requirement |
| Backend/test dependencies | Base requirements plus pytest/httpx/ReportLab | Base requirements; test/statistics requirements in `requirements-dev.txt` |
| Benchmark PDF export | ReportLab included in dev requirements | Optional `requirements-benchmark.txt` |
| Dev Container | Python-only, stale Streamlit path, port 8501 | Node + Python, Next.js + FastAPI, ports 3000/8001 |

The benchmark modules, entry points, datasets, and saved results were retained. No redundant
benchmark implementation was found safe to remove as part of this focused cleanup.

## Validation

| Check | Result |
|---|---|
| Backend test suite, project virtual environment | 341 passed |
| Project virtual-environment `pip check` | No broken requirements |
| Frontend ESLint | Passed |
| Dev Container JSON parse | Passed |
| `git diff --check` | Passed; Git printed only Windows line-ending normalization warnings |
| Matched research benchmarks | Not rerun; algorithms and thresholds were unchanged |
| Frontend TypeScript check | Not claimed: a TypeScript process terminated with Node heap exhaustion; no frontend TypeScript source changed |

## Remaining risks and unverified behavior

- The stream tests exercise event ordering and revised-answer behavior with scripted
  collaborators; no live LLM/Qdrant timing or end-to-end streaming benchmark was run.
- TypeScript checking remains unverified because the attempted process exhausted Node's
  configured heap. Frontend lint passed and no frontend TypeScript files changed.
- The Dev Container starts the two application servers but does not provision PostgreSQL,
  credentials, Qdrant, Redis, or an LLM endpoint; those remain setup prerequisites.
- `PROJECT_ALL_IN_ONE.txt` is a retained source snapshot and may not reflect this cleanup.
  No verified regeneration workflow was found, so it was not edited or deleted.
