# Document-QA architecture comparison -- retrieval only (no LLM answers)

Document: **A Suitable Boy Vikram Seth.pdf** | LLM: **none** | 1 questions | run 2026-12-03 10:08 to 2026-12-03 10:09 | commit `60bf1d9*` | seed 0, temperature 0

## Architectures

| Name | What it is | Source |
|---|---|---|
| `dense_k5` | dense top-5 | naive RAG |
| `hybrid_k5` | dense + BM25 (RRF) top-5 | standard hybrid RAG |
| `hybrid_rerank_k5` | hybrid + cross-encoder top-5 | standard advanced RAG |

All architectures use the same index, embedder and cross-encoder; no LLM answers are generated, and SnapRAG's planner and HyDE run their offline fallbacks. Questions: 1 multi_hop (0 unanswerable or false-premise). Scoring is by fixed patterns, not by an LLM judge.

## Dataset

1 questions written by reading the book; every answerable question lists the facts an answer needs and the gold pages that hold them (2 distinct pages, from page 11 to 31). Multi-hop questions need facts from two or more pages that are not neighbours.
This is an evenly spaced sample of 1 of the dataset's 75 questions (question i of the sample is question floor(i x 75.00) of the dataset, `--sample 1`). It was chosen by position, not by any result, only to fit the free-tier request limit, and is the same for every architecture.

| Question type | Easy | Medium | Hard | Total |
|---|---|---|---|---|
| multi_hop | 0 | 1 | 0 | 1 |
| **all** | 0 | 1 | 0 | 1 |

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

## Retrieval quality

Context recall = share of required facts present in the pages the LLM read. Page hit = a gold page was read. These are measured on answerable questions only.

| Architecture | Context recall (95% CI) | Page hit (exact 95% CI) | Gold pages read | Pages read (mean) | Context (characters) |
|---|---|---|---|---|---|
| `dense_k5` | 50.0% (50-50) | 1/1 = 100.0% (2-100) | 50.0% | 5.0 | 8,510 |
| `hybrid_k5` | 50.0% (50-50) | 1/1 = 100.0% (2-100) | 50.0% | 5.0 | 8,510 |
| `hybrid_rerank_k5` | 50.0% (50-50) | 1/1 = 100.0% (2-100) | 50.0% | 5.0 | 8,849 |

### Context recall by question type

| Architecture | multi_hop (n=1) |
|---|---|
| `dense_k5` | 50.0% |
| `hybrid_k5` | 50.0% |
| `hybrid_rerank_k5` | 50.0% |

## Notes

- One document, one LLM and 1 questions written by reading the book: the intervals show how little this many questions can separate close systems. Treat differences that are not marked better or worse as noise.
- The published methods are simplified re-implementations from the papers' descriptions, run on the same small LLM as everything else; they are not the authors' trained models or code, so a result here does not reproduce a paper's own numbers.
- The book is a scanned novel; some pages have broken text, which lowers every architecture equally. It is under copyright, so neither the PDF nor its page text is released; the questions, answers and gold page numbers are.
- `closed_book` shows what the LLM already knows about this famous novel; a retrieval system should beat it on details and on the unanswerable questions.
- Scoring requires every fact in the answer, so an answer that is right but leaves one fact out counts as wrong; the fact score shows the partial credit.
