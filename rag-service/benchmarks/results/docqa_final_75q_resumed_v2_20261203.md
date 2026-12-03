# Document-QA architecture comparison -- answers

Document: **A Suitable Boy Vikram Seth.pdf** | LLM: **gemini-3.5-flash-lite** | 75 questions | run 2026-12-03T09:00:56.803188+00:00 to 2026-12-03T09:28:04.968429+00:00 | commit `60bf1d9cdbf6a9dbd1acfa7f1f11dbf571aacfb9` | seed 0, temperature 0

## Architectures

| Name | What it is | Source |
|---|---|---|
| `hybrid_rerank_k5` | hybrid + cross-encoder top-5 | standard advanced RAG |
| `snaprag_fixed_k` | SnapRAG retrieval + confidence check, no extra batches (fixed-k) | this work |
| `snaprag` | SnapRAG: intent-sized batches + AB-RAG | this work |

All architectures use the same index, embedder, cross-encoder, answer prompt and LLM. Questions: 6 aggregation, 16 detail, 7 false_premise, 14 inference, 23 multi_hop, 7 numeric, 2 unanswerable (9 unanswerable or false-premise). Scoring is by fixed patterns, not by an LLM judge.

## Question status

Only successful rows contribute to answer-quality and verifier summaries. Failed, rate-limited, skipped and pending rows remain visible here.

| Architecture | success | failed | rate_limited | skipped | pending |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 75 | 0 | 0 | 0 | 0 |
| `snaprag_fixed_k` | 75 | 0 | 0 | 0 | 0 |
| `snaprag` | 75 | 0 | 1 | 0 | 0 |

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

## Summary

Accuracy ranking: `snaprag` 76%; `hybrid_rerank_k5` 72%; `snaprag_fixed_k` 71%.

- Against SnapRAG without the extra AB-RAG batches (`snaprag_fixed_k`), i.e. the effect of the adaptive batches: 76.0% against 70.7%, +5.3 pp (-3 to +13); won 7, lost 3, tied 65; p=0.344, Holm 0.688; **no clear difference**.
- Against a standard hybrid + cross-encoder pipeline (`hybrid_rerank_k5`): 76.0% against 72.0%, +4.0 pp (-5 to +13); won 8, lost 5, tied 62; p=0.581, Holm 0.688; **no clear difference**.
- Cost: `snaprag` makes 5.5 LLM calls per question; .

## Answer quality

| Architecture | Accuracy, all questions (exact 95% CI) | vs `dense_k5` | Answerable only | Mean fact score | Unanswerable handled | Refused an answerable question |
|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 54/75 = 72.0% (60-82) | - | 45/66 = 68.2% (56-79) | 78.8% (71-87) | 9/9 (100%) | 5/66 (8%) |
| `snaprag_fixed_k` | 53/75 = 70.7% (59-81) | - | 44/66 = 66.7% (54-78) | 82.4% (75-89) | 9/9 (100%) | 3/66 (5%) |
| `snaprag` | **57/75 = 76.0% (65-85)** | - | 48/66 = 72.7% (60-83) | 85.7% (79-92) | 9/9 (100%) | 2/66 (3%) |

## Retrieval quality

Context recall = share of required facts present in the pages the LLM read. Page hit = a gold page was read. These are measured on answerable questions only.

| Architecture | Context recall (95% CI) | Page hit (exact 95% CI) | Gold pages read | Pages read (mean) | Context (characters) |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 80.8% (73-88) | 58/66 = 87.9% (78-95) | 69.2% | 5.0 | 4,361 |
| `snaprag_fixed_k` | 84.5% (77-91) | 63/66 = 95.5% (87-99) | 78.7% | 5.2 | 7,461 |
| `snaprag` | **87.8% (81-93)** | 64/66 = 97.0% (89-100) | 81.2% | 6.4 | 9,046 |

## Citation and answer faithfulness

Citation precision is the share of answer page citations that resolve to retrieved sources; citation recall is the share of gold pages cited. Citation page accuracy checks cited pages against gold pages. Unsupported citation rate is a deterministic check that a cited source contains at least one expected fact pattern; it is not statement-level entailment. Faithfulness is the shared post-hoc verifier's answer-level verdict against retrieved context; completeness is reported separately and means all requested parts were answered at the requested specificity. Unsupported-answer rate is the share of verified answers for which it lists one or more unsupported claims; claim lists are capped by the verifier prompt, so this is not a per-claim precision estimate. Verifier verdicts are not independent gold labels.

| Architecture | Citation precision | Citation recall | Citation page accuracy | Citation coverage | Invalid citation rate | Unsupported citation rate | Faithful answers | Complete answers | Unsupported-answer rate | Unsupported claims / answer | Verified / answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 63/63 = 100.0% (94-100) | 66.4% (58-75) | 86.3% (79-93) | 63/75 = 84.0% (74-91) | 0/69 = 0.0% (0-5) | 10.3% (4-17) | 75/75 = 100.0% (95-100) | 48/75 = 64.0% (52-75) | 0/75 = 0.0% (0-5) | 0.0 | 75/75 |
| `snaprag_fixed_k` | 61/61 = 100.0% (94-100) | 70.6% (62-79) | 90.1% (85-95) | 61/75 = 81.3% (71-89) | 0/67 = 0.0% (0-5) | 8.4% (4-14) | 75/75 = 100.0% (95-100) | 48/75 = 64.0% (52-75) | 0/75 = 0.0% (0-5) | 0.0 | 75/75 |
| `snaprag` | 64/64 = 100.0% (94-100) | 75.1% (68-82) | 87.6% (82-93) | 64/75 = 85.3% (75-92) | 0/69 = 0.0% (0-5) | 10.0% (5-15) | 75/75 = 100.0% (95-100) | 52/75 = 69.3% (58-79) | 0/75 = 0.0% (0-5) | 0.0 | 75/75 |

### Verified faithfulness by question type

| Architecture | detail | numeric | aggregation | multi_hop | inference | false_premise | unanswerable |
|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 16/16 = 100.0% (79-100) | 7/7 = 100.0% (59-100) | 6/6 = 100.0% (54-100) | 23/23 = 100.0% (85-100) | 14/14 = 100.0% (77-100) | 7/7 = 100.0% (59-100) | 2/2 = 100.0% (16-100) |
| `snaprag_fixed_k` | 16/16 = 100.0% (79-100) | 7/7 = 100.0% (59-100) | 6/6 = 100.0% (54-100) | 23/23 = 100.0% (85-100) | 14/14 = 100.0% (77-100) | 7/7 = 100.0% (59-100) | 2/2 = 100.0% (16-100) |
| `snaprag` | 16/16 = 100.0% (79-100) | 7/7 = 100.0% (59-100) | 6/6 = 100.0% (54-100) | 23/23 = 100.0% (85-100) | 14/14 = 100.0% (77-100) | 7/7 = 100.0% (59-100) | 2/2 = 100.0% (16-100) |

### Answer completeness by question type

| Architecture | detail | numeric | aggregation | multi_hop | inference | false_premise | unanswerable |
|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 14/16 = 87.5% (62-98) | 5/7 = 71.4% (29-96) | 5/6 = 83.3% (36-100) | 12/23 = 52.2% (31-73) | 9/14 = 64.3% (35-87) | 3/7 = 42.9% (10-82) | 0/2 = 0.0% (0-84) |
| `snaprag_fixed_k` | 12/16 = 75.0% (48-93) | 5/7 = 71.4% (29-96) | 6/6 = 100.0% (54-100) | 14/23 = 60.9% (39-80) | 10/14 = 71.4% (42-92) | 1/7 = 14.3% (0-58) | 0/2 = 0.0% (0-84) |
| `snaprag` | 14/16 = 87.5% (62-98) | 6/7 = 85.7% (42-100) | 5/6 = 83.3% (36-100) | 15/23 = 65.2% (43-84) | 10/14 = 71.4% (42-92) | 2/7 = 28.6% (4-71) | 0/2 = 0.0% (0-84) |

### Context recall by question type

| Architecture | detail (n=16) | numeric (n=7) | aggregation (n=6) | multi_hop (n=23) | inference (n=14) |
|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 93.8% | 69.0% | 88.9% | 73.2% | 81.0% |
| `snaprag_fixed_k` | 83.3% | 61.9% | 90.3% | 84.1% | 95.2% |
| `snaprag` | 90.6% | 76.2% | 90.3% | 84.1% | 95.2% |

## Cost and speed

Tokens are the provider's own counts, summed over all calls of a question (rows run before token counting was added show a dash). Active seconds exclude the time the client waited for the request-rate limit; wall seconds include it, so they depend on the rate limit, not the method.

| Architecture | LLM calls | Prompt tokens | Completion tokens | Pages read | Accuracy per call | Active seconds (median / p95) | Wall seconds (median) | Errors |
|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 2.0 | 3,802 | 288 | 5.0 | 36.0 pp | 4.7 / 7.2 | 5.3 | 0 |
| `snaprag_fixed_k` | 4.1 | 8,759 | 561 | 5.2 | 17.3 pp | 9.9 / 13.4 | 16.9 | 0 |
| `snaprag` | 5.5 | 14,175 | 776 | 6.4 | 13.9 pp | 13.5 / 23.6 | 22.8 | 1 |

## Confidence check

The configured stop threshold is 0.8. Verifier support and confidence-threshold passage are reported separately. An answer below the stopping threshold triggers another batch of pages. A useful check separates right from wrong answers: accuracy should be higher among threshold-passing answers, and AUROC should be well above 0.5.

| Architecture | Mean confidence | Verifier says supported | Reached stop threshold (0.8) | Accuracy among threshold passes | Accuracy below threshold | AUROC of confidence |
|---|---|---|---|---|---|---|
| `snaprag_fixed_k` | 0.83 | 75/75 (100%) | 37/75 (49%) | 29/37 = 78.4% (62-90) | 24/38 = 63.2% (46-78) | 0.55 |
| `snaprag` | 0.85 | 75/75 (100%) | 50/75 (67%) | 39/50 = 78.0% (64-88) | 18/25 = 72.0% (51-88) | 0.55 |

## Accuracy by question type

| Architecture | detail (n=16) | numeric (n=7) | aggregation (n=6) | multi_hop (n=23) | inference (n=14) | false_premise (n=7) | unanswerable (n=2) |
|---|---|---|---|---|---|---|---|
| `hybrid_rerank_k5` | 15/16 (94%) | 4/7 (57%) | 4/6 (67%) | 13/23 (57%) | 9/14 (64%) | 7/7 (100%) | 2/2 (100%) |
| `snaprag_fixed_k` | 12/16 (75%) | 4/7 (57%) | 4/6 (67%) | 15/23 (65%) | 9/14 (64%) | 7/7 (100%) | 2/2 (100%) |
| `snaprag` | 14/16 (88%) | 5/7 (71%) | 4/6 (67%) | 14/23 (61%) | 11/14 (79%) | 7/7 (100%) | 2/2 (100%) |

## Accuracy by difficulty

| Architecture | easy (n=4) | medium (n=36) | hard (n=35) |
|---|---|---|---|
| `hybrid_rerank_k5` | 4/4 (100%) | 25/36 (69%) | 25/35 (71%) |
| `snaprag_fixed_k` | 3/4 (75%) | 27/36 (75%) | 23/35 (66%) |
| `snaprag` | 4/4 (100%) | 28/36 (78%) | 25/35 (71%) |

## `snaprag` against every other architecture (paired, same questions)

Each cell: mean difference in percentage points (95% bootstrap interval); questions won, lost and tied; raw p-value and Holm-adjusted p-value over the 2 comparisons; the verdict.

| Compared with | Accuracy difference | Fact-score difference | Context-recall difference |
|---|---|---|---|
| `hybrid_rerank_k5` | +4.0 pp (-5 to +13); won 8, lost 5, tied 62; p=0.581, Holm 0.688; **no clear difference** | +6.1 pp (+1 to +12); won 11, lost 5, tied 59; p=0.073, Holm 0.147; **no clear difference** | +6.9 pp (+1 to +14); won 10, lost 4, tied 52; p=0.059, Holm 0.118; **no clear difference** |
| `snaprag_fixed_k` | +5.3 pp (-3 to +13); won 7, lost 3, tied 65; p=0.344, Holm 0.688; **no clear difference** | +2.9 pp (-1 to +7); won 7, lost 3, tied 65; p=0.191, Holm 0.191; **no clear difference** | +3.3 pp (-1 to +8); won 4, lost 1, tied 61; p=0.131, Holm 0.131; **no clear difference** |

## Questions `snaprag` got wrong (18 of 75)

- **q01** (multi_hop, medium): At whose house does Savita and Pran's wedding take place, and in which locality of Brahmpur does that house stand?  
  expected: It takes place at Prem Nivas, the Kapoor family house, in the locality of Pasand Bagh.  
  answered: The text states: - The wedding takes place at the groom's father, Mr Mahesh Kapoor's, large family house named Prem Nivas (PDF p. 11). - Not found in the retrieved text: the specific name of the locality (the context only describes it generally as "the quietes
- **q05** (aggregation, medium): What was Dr Kishen Chand Seth's profession, and what was his diet restricted to?  
  expected: He was a radiologist (septuagenarian); his diet was boiled eggs, weak tea, lemon squash and arrowroot biscuits.  
  answered: The text states: - Dr Kishen Chand Seth had retired as Principal from a medical college (PDF p. 70). - Due to a digestive disorder combined with diabetes, his diet was confined to boiled eggs, weak tea, lemon squash, and arrowroot biscuits (PDF p. 34).
- **q06** (multi_hop, medium): Where does Arun Mehra work, what is his brother Varun studying, and where do the two of them live?  
  expected: Arun is an executive at Bentsen & Pryce in Calcutta; Varun studies mathematics at Calcutta University and lives with Arun and Meenakshi in Calcutta.  
  answered: Not found in the retrieved text: where Arun Mehra works. Varun is studying mathematics at Calcutta University (PDF p. 22). They live together in Arun and Meenakshi's small ground-floor flat in Sunny Park (PDF p. 22, PDF p. 49). --- ⚠️ This answer is incomplete
- **q13** (detail, medium): Who saved the convoy Kedarnath was travelling in when it was attacked near the Ravi Bridge?  
  expected: A Gurkha regiment coming from the other side opened fire and the attackers fled.  
  answered: Insufficient information found. --- ⚠️ This answer is incomplete because requested details were not recovered: - Who saved the convoy
- **q19** (multi_hop, hard): What match did Dr Seth suggest for Lata, and what did he say about a possible double wedding involving Maan?  
  expected: He suggested a young radiologist at the Prince of Wales; he said they could have captured Maan for a double wedding, but Maan was now said to be engaged to a Banaras girl.  
  answered: Not found in the retrieved text: The match Dr Seth suggested for Lata. Not found in the retrieved text: What Dr Seth said about a possible double wedding involving Maan. --- ⚠️ This answer is incomplete because requested details were not recovered: - The match
- **q20** (multi_hop, hard): What happened when Mrs Rupa Mehra and her four children went to live with her father after her husband's death?  
  expected: It lasted only a few months and was a disaster; Seth accused her of making eyes at his colleagues, Arun threatened to beat him up, and she left with the children for Darjeeling.  
  answered: Based on the provided text: The text states: After the death of Raghubir Mehra, Mrs Rupa Mehra and her family went to live with her father—who had not yet remarried at the time—because of her straitened finances, and because she thought he might be lonely and 
- **q29** (inference, hard): What arguments does Professor Mishra use against putting Joyce on the syllabus?  
  expected: He says India should not follow the American dissertation mill, that Ulysses and Finnegans Wake are unreadable and unhealthy for students, and that they encourage sloppy writing.  
  answered: ### Arguments Used by Professor Mishra Against Putting James Joyce on the Syllabus The context details the following points and arguments raised by Professor Mishra regarding the proposal to include James Joyce: * **Need for Convincing:** When the proposal was
- **q32** (multi_hop, hard): How did the unrest at Misri Mandi begin?  
  expected: A fight in a cheap drinking place (the kalari's joint) between a trader's assistant and three jatavs left a man blind in one eye; a crowd of jatavs then gathered at the Govind Shoe Mart and threatened to burn the stall.  
  answered: Based on the provided text, the unrest began following a fight the previous evening inside a cheap drinking place along the unpaved road leading toward the tannery from Old Brahmpur (PDF p. 172). Specifically, a trader's assistant, drinking alone and already i
- **q33** (multi_hop, hard): What orders did Home Minister L.N. Agarwal give District Magistrate Krishan Dayal about Misri Mandi, and what practical objection did the DM raise?  
  expected: He told him to guard the entrances of the Govind Shoe Mart and disperse pickets, reading Section 144 and firing if necessary; the DM objected that police were tied up at the Shiva Temple site.  
  answered: The text states that Home Minister L.N. Agarwal instructed District Magistrate Krishan Dayal to guard the entrance of the Govind Shoe Mart, station police along the main road of Misri Mandi and at entrances like the Govind Shoe Mart and Brahmpur Shoe Mart, and
- **q36** (multi_hop, hard): How was the police action at Baitar House stopped, and who carried the appeal to the Chief Minister?  
  expected: Zainab wrote a letter that Murtaza Ali and little Hassan carried to the Chief Minister, who phoned Agarwal and ordered him to call it off and make the police leave.  
  answered: The text states: * **Who carried the appeal:** Murtaza Ali carried the appeal to the Chief Minister by presenting him with a letter (PDF p. 241). * **How the police action was stopped:** Upon reading the letter, the Chief Minister telephoned Home Minister L.N.
- **q37** (inference, medium): On what legal pretext did L.N. Agarwal plan to act against Baitar House?  
  expected: He thought part of Baitar House could be treated as evacuee property because Begum Abida Khan's husband had gone to Pakistan, and he phoned the Custodian of Evacuee Property.  
  answered: The text states that L.N. Agarwal planned to act against Baitar House by construing some part of it as evacuee property on the grounds that that woman's husband was living in Pakistan (PDF p. 233).
- **q40** (numeric, hard): On what payment terms were zamindars to be compensated, according to Begum Abida Khan?  
  expected: Half in government bonds, and the rest in instalments over twenty-five years.  
  answered: According to Begum Abida Khan, the compensation amount being paid to zamindars is a pittance, half of which is expected to be accepted in government bonds of uncertain date (PDF p. 243). Furthermore, the payment is on a graduated scale, and the government spli
- **q41** (numeric, medium): How many people did Begum Abida Khan say were being dispossessed by the bill?  
  expected: Eight lakh people.  
  answered: The text does not state an exact total number of people being dispossessed by the bill, though it notes that "hundreds of people" depend on the establishments of larger landlords (PDF p. 244). Not found in the retrieved text: The exact number of people being d
- **q45** (aggregation, hard): Which students and which accompanist were in Ustad Majeed Khan's class that morning?  
  expected: Malati Trivedi, a young man (the boy), two young women, a shy Bengali woman and Veena Tandon, with Motu Chand on tabla.  
  answered: The text states that the accompanist was the tabla player Motu Chand (PDF p. 259). The students present included a young man (referred to as "the boy"), Malati Trivedi, and another young woman initially (PDF p. 258, 259, 261), followed by two more female stude
- **q46** (inference, hard): Why was Ustad Majeed Khan upset about the Shiva Temple, and what did he ask Veena to tell her father?  
  expected: The temple being built in Chowk near his house would let the conch compete with the muezzin's call to prayer; he asked her to tell her father, the Minister, to help protect their religion.  
  answered: The text states: * **Why he was upset about the Shiva Temple:** He was concerned that people would start singing bhajans from the temple while they were at prayer, which could only end badly (PDF p. 266). * **What he asked Veena to tell her father:** He asked 
- **q48** (multi_hop, hard): Why is Ishaq Khan trying to get his brother-in-law moved, and how do artists' grades matter?  
  expected: He wants his sister's husband, a sarangi player and staff artist, moved from AIR Lucknow to AIR Brahmpur; the Station Director would not swap a B-plus artist like Rafiq for a B-grade one.  
  answered: The text states the following: - **Why his brother-in-law's family needed to move:** After their father's death, Ishaq and his sister had to support their three young brothers, which was one reason why it was important that his sister's family move from Luckno
- **q49** (detail, medium): What gift does Ishaq bring Tasneem and how does Saeeda Bai react to it?  
  expected: A baby hill parakeet; Saeeda Bai says no more birds in the house ('One singer is enough') and tells him to get rid of it.  
  answered: The text states: Ishaq brings a baby hill parakeet, which initially looks like a soft ball of fluffy material wrapped in a handkerchief (PDF p. 151, PDF p. 153). Saeeda Bai reacts by hugging Tasneem, telling her to get a cage from Ammi-jaan's old room to polis
- **q50** (multi_hop, medium): Why does Firoz come to Saeeda Bai's house, and what does he see there?  
  expected: He brings the monthly envelope from his father the Nawab Sahib, and meets Tasneem carrying a birdcage.  
  answered: ### Reason for Firoz's Visit * **Delivery from his father:** Firoz comes to Saeeda Bai's house to bring an envelope from his father, the Nawab Sahib (PDF p. 159). * **Message for Maan:** He also comes because he had promised Maan that he would send a message t

## Notes

- One document, one LLM and 75 questions written by reading the book: the intervals show how little this many questions can separate close systems. Treat differences that are not marked better or worse as noise.
- The published methods are simplified re-implementations from the papers' descriptions, run on the same small LLM as everything else; they are not the authors' trained models or code, so a result here does not reproduce a paper's own numbers.
- The book is a scanned novel; some pages have broken text, which lowers every architecture equally. It is under copyright, so neither the PDF nor its page text is released; the questions, answers and gold page numbers are.
- `closed_book` shows what the LLM already knows about this famous novel; a retrieval system should beat it on details and on the unanswerable questions.
- Scoring requires every fact in the answer, so an answer that is right but leaves one fact out counts as wrong; the fact score shows the partial credit.
