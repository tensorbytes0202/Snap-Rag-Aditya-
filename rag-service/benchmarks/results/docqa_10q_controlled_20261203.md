# Document-QA architecture comparison -- answers

Document: **A Suitable Boy Vikram Seth.pdf** | LLM: **gemini-3.5-flash-lite** | 10 questions | run 2026-12-03T06:40:15.466143+00:00 to 2026-12-03T06:49:13.120534+00:00 | commit `60bf1d9cdbf6a9dbd1acfa7f1f11dbf571aacfb9` | seed 0, temperature 0

## Architectures

| Name | What it is | Source |
|---|---|---|
| `hybrid_rerank_k5` | hybrid + cross-encoder top-5 | standard advanced RAG |
| `snaprag_fixed_k` | SnapRAG retrieval + confidence check, no extra batches (fixed-k) | this work |
| `snaprag` | SnapRAG: intent-sized batches + AB-RAG | this work |

All architectures use the same index, embedder, cross-encoder, answer prompt and LLM. Questions: 1 aggregation, 3 detail, 1 false_premise, 2 inference, 2 multi_hop, 1 numeric (1 unanswerable or false-premise). Scoring is by fixed patterns, not by an LLM judge.

## Question status

Only successful rows contribute to answer-quality and verifier summaries. Failed, rate-limited, skipped and pending rows remain visible here.

| Architecture | success | failed | rate_limited | skipped | pending |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 10 | 0 | 0 | 0 | 0 |
| `snaprag_fixed_k` | 10 | 0 | 0 | 0 | 0 |
| `snaprag` | 10 | 0 | 0 | 0 | 0 |

## Dataset

10 questions written by reading the book; every answerable question lists the facts an answer needs and the gold pages that hold them (23 distinct pages, from page 11 to 404). Multi-hop questions need facts from two or more pages that are not neighbours.
This is an evenly spaced sample of 10 of the dataset's 75 questions (question i of the sample is question floor(i x 7.50) of the dataset, `--sample 10`). It was chosen by position, not by any result, only to fit the free-tier request limit, and is the same for every architecture.

| Question type | Easy | Medium | Hard | Total |
|---|---|---|---|---|
| aggregation | 0 | 0 | 1 | 1 |
| detail | 1 | 2 | 0 | 3 |
| false_premise | 0 | 0 | 1 | 1 |
| inference | 0 | 0 | 2 | 2 |
| multi_hop | 0 | 1 | 1 | 2 |
| numeric | 0 | 1 | 0 | 1 |
| **all** | 1 | 4 | 5 | 10 |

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

Accuracy ranking: `snaprag` 70%; `hybrid_rerank_k5` 60%; `snaprag_fixed_k` 60%.

- Against SnapRAG without the extra AB-RAG batches (`snaprag_fixed_k`), i.e. the effect of the adaptive batches: 70.0% against 60.0%, +10.0 pp (+0 to +30); won 1, lost 0, tied 9; p=1.000, Holm 1.000; **no clear difference**.
- Against a standard hybrid + cross-encoder pipeline (`hybrid_rerank_k5`): 70.0% against 60.0%, +10.0 pp (+0 to +30); won 1, lost 0, tied 9; p=1.000, Holm 1.000; **no clear difference**.
- Cost: `snaprag` makes 4.6 LLM calls per question; .

## Answer quality

| Architecture | Accuracy, all questions (exact 95% CI) | vs `dense_k5` | Answerable only | Mean fact score | Unanswerable handled | Refused an answerable question |
|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 6/10 = 60.0% (26-88) | - | 5/9 = 55.6% (21-86) | 81.5% (67-94) | 1/1 (100%) | 0/9 (0%) |
| `snaprag_fixed_k` | 6/10 = 60.0% (26-88) | - | 5/9 = 55.6% (21-86) | 77.8% (56-96) | 1/1 (100%) | 1/9 (11%) |
| `snaprag` | **7/10 = 70.0% (35-93)** | - | 6/9 = 66.7% (30-93) | 87.0% (74-96) | 1/1 (100%) | 0/9 (0%) |

## Retrieval quality

Context recall = share of required facts present in the pages the LLM read. Page hit = a gold page was read. These are measured on answerable questions only.

| Architecture | Context recall (95% CI) | Page hit (exact 95% CI) | Gold pages read | Pages read (mean) | Context (characters) |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 81.5% (67-94) | 9/9 = 100.0% (66-100) | 74.1% | 5.0 | 6,846 |
| `snaprag_fixed_k` | **87.0% (74-96)** | 9/9 = 100.0% (66-100) | 83.3% | 5.7 | 8,551 |
| `snaprag` | **87.0% (74-96)** | 9/9 = 100.0% (66-100) | 79.6% | 6.0 | 8,898 |

## Citation and answer faithfulness

Citation precision is the share of answer page citations that resolve to retrieved sources; citation recall is the share of gold pages cited. Citation page accuracy checks cited pages against gold pages. Unsupported citation rate is a deterministic check that a cited source contains at least one expected fact pattern; it is not statement-level entailment. Faithfulness is the shared post-hoc verifier's answer-level verdict against retrieved context; completeness is reported separately and means all requested parts were answered at the requested specificity. Unsupported-answer rate is the share of verified answers for which it lists one or more unsupported claims; claim lists are capped by the verifier prompt, so this is not a per-claim precision estimate. Verifier verdicts are not independent gold labels.

| Architecture | Citation precision | Citation recall | Citation page accuracy | Citation coverage | Invalid citation rate | Unsupported citation rate | Faithful answers | Complete answers | Unsupported-answer rate | Unsupported claims / answer | Verified / answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 9/9 = 100.0% (66-100) | 74.1% (63-87) | 95.6% (87-100) | 9/10 = 90.0% (55-100) | 0/10 = 0.0% (0-31) | 0/10 = 0.0% (0-31) | 10/10 = 100.0% (69-100) | 7/10 = 70.0% (35-93) | 0/10 = 0.0% (0-31) | 0.0 | 10/10 |
| `snaprag_fixed_k` | 9/9 = 100.0% (66-100) | 79.6% (67-93) | 9/9 = 100.0% (66-100) | 9/10 = 90.0% (55-100) | 0/9 = 0.0% (0-34) | 0/10 = 0.0% (0-31) | 10/10 = 100.0% (69-100) | 8/10 = 80.0% (44-97) | 0/10 = 0.0% (0-31) | 0.0 | 10/10 |
| `snaprag` | 9/9 = 100.0% (66-100) | 72.2% (54-89) | 91.7% (81-100) | 9/10 = 90.0% (55-100) | 0/10 = 0.0% (0-31) | 0/10 = 0.0% (0-31) | 10/10 = 100.0% (69-100) | 8/10 = 80.0% (44-97) | 0/10 = 0.0% (0-31) | 0.0 | 10/10 |

### Verified faithfulness by question type

| Architecture | detail | numeric | aggregation | multi_hop | inference | false_premise |
|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 3/3 = 100.0% (29-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 2/2 = 100.0% (16-100) | 2/2 = 100.0% (16-100) | 1/1 = 100.0% (2-100) |
| `snaprag_fixed_k` | 3/3 = 100.0% (29-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 2/2 = 100.0% (16-100) | 2/2 = 100.0% (16-100) | 1/1 = 100.0% (2-100) |
| `snaprag` | 3/3 = 100.0% (29-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 2/2 = 100.0% (16-100) | 2/2 = 100.0% (16-100) | 1/1 = 100.0% (2-100) |

### Answer completeness by question type

| Architecture | detail | numeric | aggregation | multi_hop | inference | false_premise |
|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 3/3 = 100.0% (29-100) | 0/1 = 0.0% (0-98) | 1/1 = 100.0% (2-100) | 1/2 = 50.0% (1-99) | 2/2 = 100.0% (16-100) | 0/1 = 0.0% (0-98) |
| `snaprag_fixed_k` | 3/3 = 100.0% (29-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 1/2 = 50.0% (1-99) | 2/2 = 100.0% (16-100) | 0/1 = 0.0% (0-98) |
| `snaprag` | 3/3 = 100.0% (29-100) | 1/1 = 100.0% (2-100) | 1/1 = 100.0% (2-100) | 1/2 = 50.0% (1-99) | 2/2 = 100.0% (16-100) | 0/1 = 0.0% (0-98) |

### Context recall by question type

| Architecture | detail (n=3) | numeric (n=1) | aggregation (n=1) | multi_hop (n=2) | inference (n=2) |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 100.0% | 50.0% | 66.7% | 75.0% | 83.3% |
| `snaprag_fixed_k` | 100.0% | 100.0% | 66.7% | 75.0% | 83.3% |
| `snaprag` | 100.0% | 100.0% | 66.7% | 75.0% | 83.3% |

## Cost and speed

Tokens are the provider's own counts, summed over all calls of a question (rows run before token counting was added show a dash). Active seconds exclude the time the client waited for the request-rate limit; wall seconds include it, so they depend on the rate limit, not the method.

| Architecture | LLM calls | Prompt tokens | Completion tokens | Pages read | Accuracy per call | Active seconds (median / p95) | Wall seconds (median) | Errors |
|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 2.0 | 4,844 | 195 | 5.0 | 30.0 pp | 5.5 / 9.2 | 5.5 | 0 |
| `snaprag_fixed_k` | 4.0 | 9,008 | 346 | 5.7 | 15.0 pp | 11.4 / 15.6 | 12.8 | 0 |
| `snaprag` | 4.6 | 11,017 | 414 | 6.0 | 15.2 pp | 11.1 / 14.9 | 18.2 | 0 |

## Confidence check

The AB-RAG checker judges whether the retrieved text supports the answer and gives a confidence; an answer below the stopping threshold triggers another batch of pages. A useful check separates right from wrong answers: accuracy should be higher among the answers that pass, and AUROC should be well above 0.5.

| Architecture | Mean confidence | Passed the check | Accuracy when passed | Accuracy when not passed | AUROC of confidence |
|---|---|---|---|---|---|
| `snaprag_fixed_k` | 0.86 | 10/10 (100%) | 6/10 = 60.0% (26-88) | - | 0.46 |
| `snaprag` | 0.88 | 10/10 (100%) | 7/10 = 70.0% (35-93) | - | 0.50 |

## Accuracy by question type

| Architecture | detail (n=3) | numeric (n=1) | aggregation (n=1) | multi_hop (n=2) | inference (n=2) | false_premise (n=1) |
|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 3/3 (100%) | 0/1 (0%) | 0/1 (0%) | 1/2 (50%) | 1/2 (50%) | 1/1 (100%) |
| `snaprag_fixed_k` | 3/3 (100%) | 1/1 (100%) | 0/1 (0%) | 1/2 (50%) | 0/2 (0%) | 1/1 (100%) |
| `snaprag` | 3/3 (100%) | 1/1 (100%) | 0/1 (0%) | 1/2 (50%) | 1/2 (50%) | 1/1 (100%) |

## Accuracy by difficulty

| Architecture | easy (n=1) | medium (n=4) | hard (n=5) |
|---|---|---|---|
| `hybrid_rerank_k5` | 1/1 (100%) | 2/4 (50%) | 3/5 (60%) |
| `snaprag_fixed_k` | 1/1 (100%) | 3/4 (75%) | 2/5 (40%) |
| `snaprag` | 1/1 (100%) | 3/4 (75%) | 3/5 (60%) |

## `snaprag` against every other architecture (paired, same questions)

Each cell: mean difference in percentage points (95% bootstrap interval); questions won, lost and tied; raw p-value and Holm-adjusted p-value over the 2 comparisons; the verdict.

| Compared with | Accuracy difference | Fact-score difference | Context-recall difference |
|---|---|---|---|
| `hybrid_rerank_k5` | +10.0 pp (+0 to +30); won 1, lost 0, tied 9; p=1.000, Holm 1.000; **no clear difference** | +5.0 pp (+0 to +15); won 1, lost 0, tied 9; p=1.000, Holm 1.000; **no clear difference** | +5.6 pp (+0 to +17); won 1, lost 0, tied 8; p=1.000, Holm 1.000; **no clear difference** |
| `snaprag_fixed_k` | +10.0 pp (+0 to +30); won 1, lost 0, tied 9; p=1.000, Holm 1.000; **no clear difference** | +8.3 pp (+0 to +20); won 2, lost 0, tied 8; p=0.500, Holm 1.000; **no clear difference** | +0.0 pp (+0 to +0); won 0, lost 0, tied 9; p=1.000, Holm 1.000; **no clear difference** |

## Questions `snaprag` got wrong (3 of 10)

- **q01** (multi_hop, medium): At whose house does Savita and Pran's wedding take place, and in which locality of Brahmpur does that house stand?  
  expected: It takes place at Prem Nivas, the Kapoor family house, in the locality of Pasand Bagh.  
  answered: The text states: - **House/Owner:** The wedding takes place at Prem Nivas, the family house of the groom's father, Mr Mahesh Kapoor (PDF p. 11). - **Locality:** Not found in the retrieved text: the specific name of the locality (the context describes it only a
- **q38** (aggregation, hard): How did the Democratic, Socialist and smaller parties vote on the Zamindari Abolition Bill, and what did the Democratic Party do afterwards?  
  expected: The Democratic Party voted against unanimously, the Socialists reluctantly voted for it ('half a loaf'), smaller parties and Independents mostly for it; the Democratic Party then walked out.  
  answered: The text states: * **Democratic Party:** Voted against the bill unanimously (PDF p. 256). * **Socialist Party:** Voted in favour of the bill reluctantly on the grounds that half a loaf was better than none (PDF pp. 255–256). * **Smaller parties and Independent
- **q46** (inference, hard): Why was Ustad Majeed Khan upset about the Shiva Temple, and what did he ask Veena to tell her father?  
  expected: The temple being built in Chowk near his house would let the conch compete with the muezzin's call to prayer; he asked her to tell her father, the Minister, to help protect their religion.  
  answered: The text states that Ustad Majeed Khan was upset about the Shiva Temple being constructed a couple of lanes away from his house because once people started singing bhajans from the temple while they were at prayer, it could only end badly (PDF p. 266). The tex

## Notes

- One document, one LLM and 10 questions written by reading the book: the intervals show how little this many questions can separate close systems. Treat differences that are not marked better or worse as noise.
- The published methods are simplified re-implementations from the papers' descriptions, run on the same small LLM as everything else; they are not the authors' trained models or code, so a result here does not reproduce a paper's own numbers.
- The book is a scanned novel; some pages have broken text, which lowers every architecture equally. It is under copyright, so neither the PDF nor its page text is released; the questions, answers and gold page numbers are.
- `closed_book` shows what the LLM already knows about this famous novel; a retrieval system should beat it on details and on the unanswerable questions.
- Scoring requires every fact in the answer, so an answer that is right but leaves one fact out counts as wrong; the fact score shows the partial credit.
