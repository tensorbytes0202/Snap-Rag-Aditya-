# Document-QA architecture comparison -- retrieval only (no LLM answers)

Document: **A Suitable Boy Vikram Seth.pdf** | LLM: **none** | 75 questions | run 2026-12-03 09:50 to 2026-12-03 09:53 | commit `60bf1d9*` | seed 0, temperature 0

## Architectures

| Name | What it is | Source |
|---|---|---|
| `dense_k5` | dense top-5 | naive RAG |
| `hybrid_k5` | dense + BM25 (RRF) top-5 | standard hybrid RAG |
| `hybrid_rerank_k5` | hybrid + cross-encoder top-5 | standard advanced RAG |

All architectures use the same index, embedder and cross-encoder; no LLM answers are generated, and SnapRAG's planner and HyDE run their offline fallbacks. Questions: 6 aggregation, 16 detail, 7 false_premise, 14 inference, 23 multi_hop, 7 numeric, 2 unanswerable (9 unanswerable or false-premise). Scoring is by fixed patterns, not by an LLM judge.

## Dataset

75 questions written by reading the book; every answerable question lists the facts an answer needs and the gold pages that hold them (114 distinct pages, from page 9 to 433). Multi-hop questions need facts from two or more pages that are not neighbours.

| Question type | Easy | Medium | Hard | Total |
|---|---|---|---|---|
| aggregation | 1 | 3 | 2 | 6 |
| detail | 1 | 14 | 1 | 16 |
| false_premise | 0 | 0 | 7 | 7 |
| inference | 0 | 5 | 9 | 14 |
| multi_hop | 0 | 10 | 13 | 23 |
| numeric | 2 | 4 | 1 | 7 |
| unanswerable | 0 | 0 | 2 | 2 |
| **all** | 4 | 36 | 35 | 75 |

## Metrics

- **Accuracy**: share of questions answered correctly, shown as k/n with an exact (Clopper-Pearson) 95% interval. An answerable question is correct when the answer contains every required fact (fixed patterns, no LLM judge); an unanswerable or false-premise question is correct when the answer declines or states the correction.
- **Fact score**: mean share of required facts found in the answer (partial credit, answerable questions; bootstrap interval).
- **Unanswerable handled**: accuracy on the unanswerable and false-premise questions (does the system refuse instead of inventing?).
- **Refused an answerable question**: share of answerable questions on which the answer is a refusal (over-caution).
- **Context recall**: share of required facts that appear in the pages the LLM read. It measures retrieval, independent of the answer.
- **Page hit** and **gold pages read**: whether a gold page was read, and the share of gold pages read.
- **LLM calls, tokens, pages read, seconds**: cost of one question. Tokens are the counts the provider reported (prompt and completion, all calls of the question); seconds are shown without the time spent waiting for the request-rate limit, and with it (wall).
- **Confidence check**: the AB-RAG checker's verdict on an answer (not the reconstruction check of the memory method); AUROC is the chance that a right answer has a higher confidence than a wrong one (0.5 = the confidence says nothing).
- **Comparisons** with SnapRAG are paired on the same questions: an exact two-sided sign test for right/wrong, a Wilcoxon signed-rank test for scores, Holm-Bonferroni adjustment across all 2 comparisons of each metric, and a percentile bootstrap interval (2000 resamples, seed 0) of the difference. A difference is called better or worse only when the adjusted p-value is below 0.05 and the interval excludes zero.

## Run settings

| Setting | Value |
|---|---|
| `LLM_MODEL` | gemini-3.5-flash-lite |
| `LLM_REASONING_EFFORT` | low |
| `EMBEDDING_MODEL` | BAAI/bge-small-en-v1.5 |
| `CROSS_ENCODER_MODEL` | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| `PARENT_CHUNK_SIZE` | 3000 |
| `CHILD_CHUNK_SIZE` | 800 |
| `STOP_CONFIDENCE` | 0.8 |
| `MAX_EXTRA_BATCHES` | 3 |
| `CONF_W_MODEL` | 0.5 |
| `CONF_W_SIMILARITY` | 0.25 |
| `CONF_W_SPREAD` | 0.25 |
| `LLM_REQUESTS_PER_MINUTE` | 14 |
| `temperature` | 0 |

## Retrieval quality

Context recall = share of required facts present in the pages the LLM read. Page hit = a gold page was read. These are measured on answerable questions only.

| Architecture | Context recall (95% CI) | Page hit (exact 95% CI) | Gold pages read | Pages read (mean) | Context (characters) |
|---|---|---|---|---|---|
| `dense_k5` | 0/66 = 0.0% (0-5) | 0/66 = 0.0% (0-5) | 0.0% | 0.0 | 0 |
| `hybrid_k5` | 0/66 = 0.0% (0-5) | 0/66 = 0.0% (0-5) | 0.0% | 0.0 | 0 |
| `hybrid_rerank_k5` | 0/66 = 0.0% (0-5) | 0/66 = 0.0% (0-5) | 0.0% | 0.0 | 0 |

### Context recall by question type

| Architecture | detail (n=16) | numeric (n=7) | aggregation (n=6) | multi_hop (n=23) | inference (n=14) |
|---|---|---|---|---|---|
| `dense_k5` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `hybrid_k5` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `hybrid_rerank_k5` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Notes

- One document, one LLM and 75 questions written by reading the book: the intervals show how little this many questions can separate close systems. Treat differences that are not marked better or worse as noise.
- The published methods are simplified re-implementations from the papers' descriptions, run on the same small LLM as everything else; they are not the authors' trained models or code, so a result here does not reproduce a paper's own numbers.
- The book is a scanned novel; some pages have broken text, which lowers every architecture equally. It is under copyright, so neither the PDF nor its page text is released; the questions, answers and gold page numbers are.
- `closed_book` shows what the LLM already knows about this famous novel; a retrieval system should beat it on details and on the unanswerable questions.
- Scoring requires every fact in the answer, so an answer that is right but leaves one fact out counts as wrong; the fact score shows the partial credit.
