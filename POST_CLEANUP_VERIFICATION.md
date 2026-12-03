# Post-cleanup verification

Date: 2026-12-03

## Summary

The cleanup review found no cross-user document or answer-cache exposure in the inspected
paths. It did identify two confirmed behavior gaps and addressed them with focused changes:

1. Authenticated non-guest requests could proceed when no active document was selected.
   The owner filter still applied to dense retrieval, but the route could enter the
   all-owned-documents path, and BM25 could receive a missing document name. Both query
   endpoints now require an active document registered to the authenticated user.
2. An exception in the streaming retrieval/memory worker escaped from `Future.result()`
   and terminated the stream without a query error event. The stream now emits an `error`
   event and terminates cleanly.

No retrieval algorithms, snapshot integrity, CIS policy, verified reconstruction, memory
budget, or AB-RAG thresholds were changed.

## Tenant isolation

### Request identity and document scope

For both `POST /query` and `POST /query/stream`, FastAPI obtains the caller from
`get_current_user_id`. Each route resolves the active document using that user ID and
checks `is_document_indexed(user_id, active_document)` before quota reservation or query
execution. A missing, stale, or foreign active selection is rejected with HTTP 400. This
guard applies equally to authenticated users and guests.

Batch processing passes the authenticated ID through `query_service.process_query` to
`query_context.retrieve_context`, which derives the owner key before retrieval. Streaming
uses the same shared context helper. AB-RAG's follow-up retrieval also receives the same
owner key. Qdrant searches include the mandatory owner condition; BM25 loads the index from
the owner's document key. The answer-cache key includes the owner key and active document.

The internal retrieval helper still supports owner-scoped searches without a document
filter for research/internal use. The public FastAPI query routes no longer allow a missing
active document to invoke that mode.

### Targeted regression coverage

- Added route tests for both endpoints with no active document and with a document not
  indexed to the authenticated user. Each is rejected before the query service runs.
- Extended the stored-document integration test: Alice and Bob ingest different content
  under the same filename, ask the same question through both authenticated batch and
  streaming endpoints, and each answer context contains only that user's evidence.
- Existing tests continue to cover owner-filtered Qdrant and BM25 retrieval, distinct
  answer-cache keys, document registry ownership, and cross-user object access.

The security review found no confirmed cross-user disclosure vulnerability. The
no-active-document condition was a behavior/isolation guard gap, not evidence that another
user's content could be returned; the query routes now reject it explicitly.

## Streaming lifecycle and events

- Citations precede answer tokens; verification follows the completed answer; a better
  confidence-gated attempt is emitted as `revised`. Existing event-contract tests pass.
- Retrieval/memory worker exceptions now become an `error` event. A regression test emits a
  queued progress event before raising, then confirms that the queue is drained, the error
  is emitted, and iteration terminates.
- A generation failure is emitted as an `error`; no verification or revision follows it.
- The existing no-results test confirms an error is sent without tokens. The existing
  unavailable-verifier behavior is intentionally unchanged: the already-delivered answer
  remains, with no verification or revision event.
- A generator-close test simulates client cancellation at the stream boundary. It releases
  a blocked worker, closes the generator, and confirms the worker has completed and no
  executor thread remains.

The worker uses synchronous retrieval/memory calls. Closing the generator waits for an
already-running worker to finish; Python cannot safely cancel a running thread. Therefore,
a provider or storage call that hangs beyond its own timeout could delay disconnect cleanup.
The test exercises generator closure with a controlled worker, not a real socket-level
disconnect.

## Frontend, Dev Container, and ports

The actual frontend is a Next.js app rooted at `frontend/`, with route groups under
`frontend/app/`, shared UI in `frontend/components/`, and service/client code under
`frontend/services/` and `frontend/lib/`. `frontend/package.json` defines `dev`, `build`,
and `lint`; the corresponding `package-lock.json` exists.

The Dev Container references existing files and entry points:

- Installs backend dependencies from `rag-service/requirements-dev.txt`.
- Runs `npm ci` in `frontend/`.
- Starts `uvicorn main:app` from `rag-service/` and `npm run dev` from `frontend/`.
- Forwards Next.js on port 3000 and FastAPI on port 8001.

These match `frontend/.env.example` (`APP_URL` 3000 and `RAG_SERVICE_URL` 8001), the local
setup instructions, and the architecture documentation. The backend Docker image uses
port 8080 by default for container deployment; this is separate from the documented local
development port 8001. PostgreSQL and external service credentials are not provisioned by
the Dev Container and remain setup prerequisites.

## Validation results

| Check | Result |
|---|---|
| Complete backend suite, project virtual environment | **348 passed, 0 failed, 1 warning** |
| Warning | Qdrant client could not check server compatibility because no Qdrant server was available in this test run |
| Project virtual-environment `pip check` | No broken requirements |
| Frontend `npm run lint` | Passed |
| Frontend TypeScript (`tsc --noEmit --pretty false`) | Passed |
| Dev Container JSON parse | Passed |
| `git diff --check` | Passed |
| Live-provider / live-Qdrant integration and research benchmark reruns | Not run |

The backend count includes seven new focused cases for active-document guards, worker and
generation failures, and stream cleanup; the stored-data test now also covers authenticated
batch and streaming requests for two users.

An untracked raw benchmark result, `rag-service/benchmarks/results/docqa_20261203_093110.json`,
was present in the worktree. Its provenance is unknown; it was left untouched and was not
used to claim validation results here.

## Remaining risks

- Disconnect cleanup was validated by closing the generator, not by aborting a live
  network connection through a production ASGI server.
- In-flight synchronous retrieval/recall cannot be forcibly cancelled; timeouts in the
  underlying provider/storage clients remain important.
- Tests use the repository's Qdrant and embedding test doubles. No live Qdrant, Redis, or
  LLM endpoint was used.
- No benchmark was rerun because retrieval and research algorithms were unchanged.
