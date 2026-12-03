# Document-QA architecture comparison -- answers

Document: **A Suitable Boy Vikram Seth.pdf** | LLM: **gemini-3.5-flash-lite** | 3 questions | run 2026-12-03T06:09:43.257502+00:00 to 2026-12-03T06:14:41.565693+00:00 | commit `60bf1d9cdbf6a9dbd1acfa7f1f11dbf571aacfb9` | seed 0, temperature 0

## Architectures

| Name | What it is | Source |
|---|---|---|
| `hybrid_rerank_k5` | hybrid + cross-encoder top-5 | standard advanced RAG |
| `snaprag_fixed_k` | SnapRAG retrieval + confidence check, no extra batches (fixed-k) | this work |
| `snaprag` | SnapRAG: intent-sized batches + AB-RAG | this work |

All architectures use the same index, embedder, cross-encoder, answer prompt and LLM. Questions: 1 detail, 1 false_premise, 1 multi_hop (1 unanswerable or false-premise). Scoring is by fixed patterns, not by an LLM judge.

## Question status

Only successful rows contribute to answer-quality and verifier summaries. Failed, rate-limited, skipped and pending rows remain visible here.

| Architecture | success | failed | rate_limited | skipped | pending |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 3 | 0 | 0 | 0 | 0 |
| `snaprag_fixed_k` | 3 | 0 | 0 | 0 | 0 |
| `snaprag` | 3 | 0 | 0 | 0 | 0 |

## Dataset

3 questions written by reading the book; every answerable question lists the facts an answer needs and the gold pages that hold them (3 distinct pages, from page 11 to 412). Multi-hop questions need facts from two or more pages that are not neighbours.
This is an evenly spaced sample of 3 of the dataset's 75 questions (question i of the sample is question floor(i x 25.00) of the dataset, `--sample 3`). It was chosen by position, not by any result, only to fit the free-tier request limit, and is the same for every architecture.

| Question type | Easy | Medium | Hard | Total |
|---|---|---|---|---|
| detail | 0 | 1 | 0 | 1 |
| false_premise | 0 | 0 | 1 | 1 |
| multi_hop | 0 | 1 | 0 | 1 |
| **all** | 0 | 2 | 1 | 3 |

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

## Summary

Accuracy ranking: `snaprag` 100%; `hybrid_rerank_k5` 67%; `snaprag_fixed_k` 67%.

- Against SnapRAG without the extra AB-RAG batches (`snaprag_fixed_k`), i.e. the effect of the adaptive batches: 100.0% against 66.7%, +33.3 pp (+0 to +100); won 1, lost 0, tied 2; p=1.000, Holm 1.000; **no clear difference**.
- Against a standard hybrid + cross-encoder pipeline (`hybrid_rerank_k5`): 100.0% against 66.7%, +33.3 pp (+0 to +100); won 1, lost 0, tied 2; p=1.000, Holm 1.000; **no clear difference**.
- Cost: `snaprag` makes 6.0 LLM calls per question; .

## Answer quality

| Architecture | Accuracy, all questions (exact 95% CI) | vs `dense_k5` | Answerable only | Mean fact score | Unanswerable handled | Refused an answerable question |
|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 2/3 = 66.7% (9-99) | - | 1/2 = 50.0% (1-99) | 75.0% (50-100) | 1/1 (100%) | 0/2 (0%) |
| `snaprag_fixed_k` | 2/3 = 66.7% (9-99) | - | 1/2 = 50.0% (1-99) | 75.0% (50-100) | 1/1 (100%) | 0/2 (0%) |
| `snaprag` | **3/3 = 100.0% (29-100)** | - | 2/2 = 100.0% (16-100) | 2/2 = 100.0% (16-100) | 1/1 (100%) | 0/2 (0%) |

## Retrieval quality

Context recall = share of required facts present in the pages the LLM read. Page hit = a gold page was read. These are measured on answerable questions only.

| Architecture | Context recall (95% CI) | Page hit (exact 95% CI) | Gold pages read | Pages read (mean) | Context (characters) |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 75.0% (50-100) | 2/2 = 100.0% (16-100) | 75.0% | 5.0 | 8,034 |
| `snaprag_fixed_k` | 75.0% (50-100) | 2/2 = 100.0% (16-100) | 75.0% | 3.0 | 4,768 |
| `snaprag` | **2/2 = 100.0% (16-100)** | 2/2 = 100.0% (16-100) | 100.0% | 5.7 | 8,736 |

## Citation and answer faithfulness

Citation precision is the share of answer page citations that resolve to retrieved sources; citation recall is the share of gold pages cited. Citation page accuracy checks cited pages against gold pages. Unsupported citation rate is a deterministic check that a cited source contains at least one expected fact pattern; it is not statement-level entailment. Faithfulness is the shared post-hoc verifier's answer-level verdict against retrieved context; completeness is reported separately and means all requested parts were answered at the requested specificity. Unsupported-answer rate is the share of verified answers for which it lists one or more unsupported claims; claim lists are capped by the verifier prompt, so this is not a per-claim precision estimate. Verifier verdicts are not independent gold labels.

| Architecture | Citation precision | Citation recall | Citation page accuracy | Citation coverage | Invalid citation rate | Unsupported citation rate | Faithful answers | Complete answers | Unsupported-answer rate | Unsupported claims / answer | Verified / answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 1/2 = 50.0% (1-99) | 25.0% (0-50) | 1/2 = 50.0% (1-99) | 1/3 = 33.3% (1-91) | 1/3 = 33.3% (1-91) | 1/3 = 33.3% (1-91) | 3/3 = 100.0% (29-100) | 1/3 = 33.3% (1-91) | 0/3 = 0.0% (0-71) | 0.0 | 3/3 |
| `snaprag_fixed_k` | 2/2 = 100.0% (16-100) | 75.0% (50-100) | 2/2 = 100.0% (16-100) | 2/3 = 66.7% (9-99) | 0/3 = 0.0% (0-71) | 16.7% (0-50) | 3/3 = 100.0% (29-100) | 2/3 = 66.7% (9-99) | 0/3 = 0.0% (0-71) | 0.0 | 3/3 |
| `snaprag` | 2/2 = 100.0% (16-100) | 2/2 = 100.0% (16-100) | 2/2 = 100.0% (16-100) | 2/3 = 66.7% (9-99) | 0/3 = 0.0% (0-71) | 0/3 = 0.0% (0-71) | 3/3 = 100.0% (29-100) | 2/3 = 66.7% (9-99) | 0/3 = 0.0% (0-71) | 0.0 | 3/3 |

### Verified faithfulness by question type

| Architecture | detail | multi_hop | false_premise |
|---|---|---|---|
| `hybrid_rerank_k5` | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) |
| `snaprag_fixed_k` | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) |
| `snaprag` | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) |

### Answer completeness by question type

| Architecture | detail | multi_hop | false_premise |
|---|---|---|---|
| `hybrid_rerank_k5` | 1/1 = 100.0% (2-100) | 0/1 = 0.0% (0-98) | 0/1 = 0.0% (0-98) |
| `snaprag_fixed_k` | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 0/1 = 0.0% (0-98) |
| `snaprag` | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 0/1 = 0.0% (0-98) |

### Context recall by question type

| Architecture | detail (n=1) | multi_hop (n=1) |
|---|---|---|
| `hybrid_rerank_k5` | 100.0% | 50.0% |
| `snaprag_fixed_k` | 100.0% | 50.0% |
| `snaprag` | 100.0% | 100.0% |

## Cost and speed

Tokens are the provider's own counts, summed over all calls of a question (rows run before token counting was added show a dash). Active seconds exclude the time the client waited for the request-rate limit; wall seconds include it, so they depend on the rate limit, not the method.

| Architecture | LLM calls | Prompt tokens | Completion tokens | Pages read | Accuracy per call | Active seconds (median / p95) | Wall seconds (median) | Errors |
|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 2.0 | 5,440 | 179 | 5.0 | 33.3 pp | 8.7 / 17.7 | 8.7 | 0 |
| `snaprag_fixed_k` | 4.0 | 6,145 | 329 | 3.0 | 16.7 pp | 10.6 / 10.9 | 10.9 | 0 |
| `snaprag` | 6.0 | 14,423 | 547 | 5.7 | 16.7 pp | 13.8 / 20.9 | 22.8 | 0 |

## Confidence check

The AB-RAG checker judges whether the retrieved text supports the answer and gives a confidence; an answer below the stopping threshold triggers another batch of pages. A useful check separates right from wrong answers: accuracy should be higher among the answers that pass, and AUROC should be well above 0.5.

| Architecture | Mean confidence | Passed the check | Accuracy when passed | Accuracy when not passed | AUROC of confidence |
|---|---|---|---|---|---|
| `snaprag_fixed_k` | 0.78 | 3/3 (100%) | 2/3 = 66.7% (9-99) | - | 1.00 |
| `snaprag` | 0.80 | 3/3 (100%) | 3/3 = 100.0% (29-100) | - | - |

## Accuracy by question type

| Architecture | detail (n=1) | multi_hop (n=1) | false_premise (n=1) |
|---|---|---|---|
| `hybrid_rerank_k5` | 1/1 (100%) | 0/1 (0%) | 1/1 (100%) |
| `snaprag_fixed_k` | 1/1 (100%) | 0/1 (0%) | 1/1 (100%) |
| `snaprag` | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |

## Accuracy by difficulty

| Architecture | medium (n=2) | hard (n=1) |
|---|---|---|
| `hybrid_rerank_k5` | 1/2 (50%) | 1/1 (100%) |
| `snaprag_fixed_k` | 1/2 (50%) | 1/1 (100%) |
| `snaprag` | 2/2 (100%) | 1/1 (100%) |

## `snaprag` against every other architecture (paired, same questions)

Each cell: mean difference in percentage points (95% bootstrap interval); questions won, lost and tied; raw p-value and Holm-adjusted p-value over the 2 comparisons; the verdict.

| Compared with | Accuracy difference | Fact-score difference | Context-recall difference |
|---|---|---|---|
| `hybrid_rerank_k5` | +33.3 pp (+0 to +100); won 1, lost 0, tied 2; p=1.000, Holm 1.000; **no clear difference** | +16.7 pp (+0 to +50); won 1, lost 0, tied 2; p=1.000, Holm 1.000; **no clear difference** | +25.0 pp (+0 to +50); won 1, lost 0, tied 1; p=1.000, Holm 1.000; **no clear difference** |
| `snaprag_fixed_k` | +33.3 pp (+0 to +100); won 1, lost 0, tied 2; p=1.000, Holm 1.000; **no clear difference** | +16.7 pp (+0 to +50); won 1, lost 0, tied 2; p=1.000, Holm 1.000; **no clear difference** | +25.0 pp (+0 to +50); won 1, lost 0, tied 1; p=1.000, Holm 1.000; **no clear difference** |

## Notes

- One document, one LLM and 3 questions written by reading the book: the intervals show how little this many questions can separate close systems. Treat differences that are not marked better or worse as noise.
- The published methods are simplified re-implementations from the papers' descriptions, run on the same small LLM as everything else; they are not the authors' trained models or code, so a result here does not reproduce a paper's own numbers.
- The book is a scanned novel; some pages have broken text, which lowers every architecture equally. It is under copyright, so neither the PDF nor its page text is released; the questions, answers and gold page numbers are.
- `closed_book` shows what the LLM already knows about this famous novel; a retrieval system should beat it on details and on the unanswerable questions.
- Scoring requires every fact in the answer, so an answer that is right but leaves one fact out counts as wrong; the fact score shows the partial credit.
