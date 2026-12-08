# SnapRAG architecture and implementation

Architecture and implementation status in this document reflect the repository as
inspected on 2026-12-02. The measured results below are limited to result artifacts
currently present in `rag-service/benchmarks/results`; incomplete and older reports are
identified rather than treated as current evidence.

## System overview

SnapRAG has a Next.js product frontend and a Python RAG service. The frontend owns
accounts and the user-facing record of conversations; the RAG service owns document
retrieval, answer generation, verification, and its append-only memory history.

```text
Browser
  │
  ▼
Next.js web app (:3000) ─────────────► TiDB Cloud (MySQL-compatible)
  │                                     users, conversations, messages,
  │ server-side short-lived JWT         documents, settings, feedback
  ▼
FastAPI RAG service (:8001)
  ├── Redis (optional answer/embedding cache)
  ├── Qdrant (owner-filtered document chunks and snapshot vectors)
  ├── ObjectStore (local files: PDFs, BM25, registry, chat logs, memory)
  └── OpenAI-compatible LLM gateway (planning, generation, checking, memory)
       └── LangSmith tracing is optional
```

TiDB is the source for frontend records, not the RAG service's document or memory
files. The service's `Conversation.backendChatId` is the link between the two histories.
The RAG service currently supports the local `ObjectStore` backend. R2 is a future
backend, not an available deployment option. Redis is optional and fail-open; Qdrant and
the LLM endpoint are required for normal document answering.

## Request path

1. The browser sends the request to Next.js. The server validates the session, scopes the
   request to that user, and calls FastAPI with a short-lived JWT. The browser does not
   receive the service token.
2. FastAPI checks the cache only for requests without conversation history or memory.
   Cache keys include the owner and active document.
3. Query planning routes the question by intent, creates subqueries and metadata filters,
   and may use HyDE for eligible short questions. Dense search in Qdrant and BM25 search
   run for each query; Qdrant requests carry the owner filter.
4. Reciprocal-rank fusion combines candidates, a cross-encoder reranks them, and the
   service selects parent passages for generation. The citations refer to pages actually
   included in the answer context.
5. In a chat, snapshot recall runs alongside document retrieval. Verified memory and
   conversation state are filtered and budgeted before answer generation.
6. The answer checker evaluates support and confidence. If confidence is below the
   configured threshold and the intent budget allows it, AB-RAG reads deeper into the
   ranking, then can widen search. The best attempt, citations, confidence, and attempt
   summaries are returned. Unsupported answers cannot pass the confidence threshold.
7. The turn is appended to the service chat log. Memory maintenance runs after the turn
   and does not block the answer.

Batch and streaming requests share `query_context.retrieve_context` for owner-scoped
retrieval and optional memory recall. The SSE path uses a small worker plus a thread-safe
event queue to forward retrieval progress while both tasks run; answer tokens, verification,
and confidence-gated revised answers retain their existing event contract without LangGraph.

```text
PDF upload → extract/OCR → parent/child chunks → embeddings + owner metadata
                                         ├──► Qdrant
                                         └──► BM25 index

Question → plan/route → dense + BM25 → RRF → rerank → parent-page context ─┐
          └────────────── snapshot recall → reconstruct → verify ──────────┤
                                                                          ▼
                                      answer → support/confidence check → response
                                                │
                                                └─ low confidence → more evidence
```

PDF text extraction uses PyMuPDF; OCR is available for image-only pages through
Tesseract. Parent and child chunks are configured separately so retrieval can match a
small child chunk while generation reads its broader parent passage.

## Long-conversation memory path

The memory pipeline keeps three related forms of state:

| Store | Contents | Implementation guarantees |
|---|---|---|
| Cold archive | Original chat turns | Append-only JSONL; event IDs make retrying an append idempotent |
| Snapshots | Facts, user statements, entities, decisions, open questions, and turn/page anchors | Create-only writes; SHA-256 content hash and `prev_hash` chain; indexed for retrieval |
| Conversation state | User-authored decisions, statements, open questions | Versioned state; candidates checked against user messages; new entries can supersede prior entries |

After each turn, the Context Quality Monitor measures the un-snapshotted window:

```text
CIS = 0.35 × grounding + 0.25 × headroom + 0.25 × coherence
      − 0.15 × contradiction
```

The default trigger is headroom below `0.20` or CIS below `0.55`, subject to a minimum
two-turn window. A snapshot extractor proposes facets and turn references; code validates
the turn references and adds anchors from recorded citations. The snapshot is hashed,
linked to its predecessor, saved once, and indexed. A failed extraction or save is
reported in the CQM log; the un-snapshotted window remains available for a later retry.

At recall time, SnapRAG retrieves similar snapshots belonging to the current user and
chat, reconstructs question-relevant sentences, and checks them in order against the
snapshot and anchored document pages, then the original archive. Only supported
sentences are eligible for the prompt. If the judge fails, no sentence from that check
is treated as verified. Verified memory is deduplicated against document context and
packed up to `λ(t) × MEMORY_CONTEXT_TOKENS`, with
`λ(t) = sigmoid(0.08 × (t − 8))` by default. Conversation state and a hand-off summary
are separate blocks and do not consume the snapshot-memory budget.

## Implementation map

| Layer | Main implementation |
|---|---|
| Web UI and server APIs | `frontend/app/`, `frontend/components/`, `frontend/services/rag.ts` |
| Frontend persistence and sessions | `frontend/prisma/schema.prisma`, `frontend/lib/` |
| FastAPI routes and startup | `rag-service/main.py`, `rag-service/app/api/routes/`, `rag-service/app/core/` |
| Query orchestration and cache | `rag-service/app/services/query_service.py`, `query_context.py`, `query_stream.py`, `query_runner.py`, `abrag.py`, `rag-service/app/cache/` |
| Dense, keyword, fusion, reranking | `rag-service/app/services/retrieval_pipeline.py`, `bm_25_service.py`, `rrf_service.py`, `reranker_services.py`, `rag-service/app/repositories/vector_repository.py` |
| Snapshot lifecycle and recall | `rag-service/app/services/context_monitor.py`, `snapshot_engine.py`, `snapshot_store.py`, `memory_retriever.py`, `reconstruction.py`, `memory_state.py`, `session_store.py` |
| File persistence and integrity | `rag-service/app/storage/`, `rag-service/app/core/identity.py`; details in `STORAGE.md` |
| Research evaluation | `rag-service/benchmarks/docqa/`, `rag-service/benchmarks/longconv/`, `rag-service/benchmarks/reconstruction_eval.py`, `rag-service/benchmarks/verifier_audit.py` |

Tenant isolation is applied to document registries, vector queries, BM25 indexes, local
PDF storage, chat/memory keys, and cache keys. Data created before owner scoping is not
silently assigned to an owner. The storage and migration constraints are documented in
[STORAGE.md](STORAGE.md).

## Metrics

### Research evaluation metrics

| Evaluation | Metrics currently supported by the benchmark code |
|---|---|
| Document QA | Exact answer accuracy with Clopper-Pearson 95% intervals; partial fact score with bootstrap intervals; unanswerable/false-premise handling; refusal on answerable questions; context fact recall; gold-page hit and gold-page recall; pages/context characters read; calls and provider-reported input/output tokens; active and wall time; confidence-check pass rate, accuracy by pass status, and AUROC; paired differences with exact sign/Wilcoxon tests and Holm correction |
| Long conversation | Probe accuracy overall, by memory type and by near/mid/far/very-far distance; exact 95% intervals; memory loss (near accuracy minus very-far accuracy); absent/trap handling; source-turn errors and excluded probes; document page-hit rate; prompt tokens, LLM calls, active time and p95; snapshot count, compression ratio, state-item count; paired comparisons |
| Reconstruction | Unsupported returned-sentence rate, fact recall, memory tokens, returned/dropped sentences, verification failures; optional hand-labelled verifier false-accept and false-reject rates |

Document-QA answer scoring and LongConv probes use fixed patterns, not an LLM judge.
Intervals do not remove the limitations of small samples, one seed, or one model family.
See the benchmark report for metric definitions and statistical procedures.

### Service instrumentation

The service has in-process counters for `snaprag_queries_total` (outcome),
`snaprag_llm_calls_total` (kind), and `snaprag_extra_batches_total` (strategy).
`count_llm_calls()` also captures per-request provider token usage and rate-limit wait
for benchmark accounting. These counters are not a persistent metrics store or a
Prometheus scrape endpoint. Operational dashboards, durable latency/error time series,
and production SLOs are not implemented.

## Current results from persisted artifacts

The following is an artifact-based snapshot as of 2026-12-02, not a new benchmark run.
The local result files are dated October 2026. See
[SnapRAG_Benchmark_Results.md](../SnapRAG_Benchmark_Results.md) for the archived report
and artifact caveats.

### Retrieval-only document QA

This is the most complete, balanced document-QA evidence currently backed by a raw result
file: 75 questions, one retrieval-only run, same index and gold facts. It measures
retrieval, not answer quality.

| Retriever | Context fact recall | Gold-page hit | Gold pages read | Passages (mean) | Context chars (mean) |
|---|---:|---:|---:|---:|---:|
| Dense top-5 | 81.2% (74–88) | 86.4% (57/66) | 69.1% | 5 | 6,432 |
| BM25 top-5 | 80.4% (72–88) | 89.4% (59/66) | 68.8% | 5 | 6,429 |
| Hybrid + reranker top-5 | 87.4% (81–93) | 95.5% (63/66) | 77.8% | 5 | 6,533 |
| Hybrid + reranker top-10 | 91.4% (86–96) | 97.0% (64/66) | 85.2% | 10 | 12,056 |
| SnapRAG fixed-k retrieval | 90.9% (85–96) | 95.5% (63/66) | 81.6% | 5 | 7,134 |

Context fact recall by question type (detail / numeric / aggregation / multi-hop / inference)
was 90.6/78.6/84.7/71.0/86.9% for dense, 83.3/54.8/68.1/83.3/90.5% for BM25,
100/69.0/88.9/79.0/95.2% for hybrid top-5, 100/85.7/94.4/84.1/95.2% for hybrid
top-10, and 100/85.7/88.9/84.1/95.2% for SnapRAG fixed-k.

The corresponding paired analysis does not show a clear context-recall difference between
SnapRAG fixed-k and the 10-page hybrid+reranker baseline after correction
(`−0.5 pp`, 95% bootstrap interval `−4 to +3`). These results do not validate
confidence-gated retrieval or SnapRAG's end-to-end answer quality.

### LongConv, one 80-turn run

The latest raw LongConv file present is `longconv_part1.json` (2026-10-26; model
`gemini-3.1-flash-lite`, seed 0, one repeat). It contains only `full`, `no_memory`, and
`archive`; one failed turn is reflected in the scored-probe denominator where applicable.

| Variant | All probes | Memory probes | Near | Mid | Far | Very far | Memory loss | Absent + trap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full SnapRAG | 17/24 = 71% (49–87) | 12/18 = 67% (41–87) | 3/4 = 75% | 4/5 = 80% | 4/5 = 80% | 1/4 = 25% | +50 pp | 5/6 = 83% |
| No memory | 6/23 = 26% (10–48) | 1/17 = 6% (0–29) | 1/4 = 25% | 0/4 = 0% | 0/5 = 0% | 0/4 = 0% | +25 pp | 5/6 = 83% |
| Archive variant | 11/24 = 46% (26–67) | 5/18 = 28% (10–54) | 2/4 = 50% | 1/5 = 20% | 1/5 = 20% | 1/4 = 25% | +25 pp | 6/6 = 100% |

For the full variant, the saved run records 19 snapshots, 1.89× mean compression,
20 state items, 34,662 mean provider-reported input tokens and 1,390 output tokens per
turn, 5.43 LLM calls per turn, 115.4 mean active seconds (107.8 p95), and a 100% document
page-hit rate on scored document turns. Its memory-probe type results are recall 10/12,
supersede 2/2, reference 0/4; absent and trap results are 4/4 and 1/2. This is one run
with wide intervals; the point estimates are descriptive and do not establish a
statistically reliable improvement.

### End-to-end answer QA and reconstruction

The answer-quality result artifacts are incomplete and have inconsistent coverage:

* `docqa_pilot30.json` contains 30-question rows for SnapRAG and several reimplemented
  architectures, but 75-question rows for some classical baselines. The saved SnapRAG
  row is 21/30 correct; fixed-k is 19/30. Because the samples are unbalanced, these
  figures should not be used for a ranking or a paired comparison.
* `docqa_full75.json.tmp` contains 49 completed `hybrid_rerank_k5` rows (31 correct)
  and no corresponding completed SnapRAG rows. It is an unfinished temporary file, not
  a full 75-question comparison.
* The earlier reconstruction demo has only five probes per mode at about 1.5×
  compression. Its 0% observed unsupported claims and 100% fact recall are a smoke
  demonstration, not evidence that the verification ladder reduces hallucinations.

Therefore the full answer benchmark, the verification ladder, confidence calibration,
and verifier audit remain unvalidated on complete, matched datasets. Do not treat the
older answer comparison tables below as current reproducible results where their
underlying raw artifact is absent.
