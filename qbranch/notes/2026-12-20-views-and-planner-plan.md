# Views and planner: plan and rules (2026-12-20)

This note gives the rules for the tests of claim C3 (view management, figure panel d) and of the planner.
We wrote the rules before the paid runs. The gate numbers in section 1 come from answer files that we had
before this note.

## 1. Gate (no new runs)

Source: `runs/musique_nall/answers/*.jsonl`, `runs/2wikimultihopqa_nall/answers/*.jsonl` and the
zero-knowledge graphs.

| Number | MuSiQue | 2Wiki |
|---|---|---|
| Question-index graph, judge accuracy | 64.3 | 89.7 |
| Gold passages | 82.5 | 91.9 |
| Wrong answers of the graph with a missing gold passage | 281 of 357 | 23 of 103 |
| Best system that we have (path plan) | 70.6 | 90.2 |

More gate numbers for MuSiQue:

- The graph links all gold passages of a question through shared entities for 367 of 1,000 questions.
  The graph is right for 74.7% of these. For these questions, 49 wrong answers have a missing gold passage.
  Thus a view that materializes graph paths can add 4.9 points at most to the one-call graph system.
- The hop answers of the gold decomposition are linked by graph facts for 171 of 1,000 questions.
- Noise floor: two runs of almost the same system (`dense_plan`, `dense_k8_plan`) have 70.6 and 70.5, but
  one of the two is right for 74.8%. Thus about 4 points of a "pick the best system" number are noise.
- `dense_plan` and `graph_qbranch_plan_noanchor` together: one of the two is right for 77.8%.
- `dense_plan` has 294 wrong answers. 176 of them have all gold passages, and the gold-passage reader is
  right for 89 of those.

Decision from the gate:

1. 2Wiki has no room. It is a regression check only.
2. A path view over the graph has a low ceiling (about 5 points on MuSiQue). We build one view (v1) as a
   candidate, but it is not the main test.
3. The main test is the claim under C3: the system can select its structure with its own questions and with
   no task labels. We call the label-free question set the self-test.

## 2. Self-test (label-free)

One item is a two-hop question that the system makes from its own graph.

- A path is a pair of facts (x, r1, e) and (e, r2, o) from two different passages. The entity e is the
  bridge. The bridge has at most 60 facts. The entities x, e and o are different.
- A writer model (the build model) gets the two facts and the two passages. It writes one question that
  names x, does not name e or o, and has the answer o. The writer can reject a path.
- Filter: the reader with the two source passages must give the answer o (judge decision). This check uses
  no task label.
- One item for each bridge entity at most.

Three item sets for each corpus:

| Set | Source of the paths | Planned size after the filter |
|---|---|---|
| `agenda` | zero-knowledge graph; the passage of the first fact raised an open question about the bridge | 400 |
| `random` | zero-knowledge graph; all other paths | 200 |
| `other` | graph of plain triples (a different build, no agenda) | 200 |

The `other` set is the control for the bias of the self-test: the items of `agenda` and `random` come from
the facts of the graph that we test.

## 3. Structures (candidate views)

The same list for MuSiQue and 2Wiki, on the benchmark questions and on the self-test:

`closed_book`, `dense`, `dense_k10`, `graph_openie`, `graph_qbranch_noq`, `graph_qbranch`,
`graph_qbranch_hist`, `dense_plan`, `graph_qbranch_plan`, and the new `graph_qbranch_pv`.

`graph_qbranch_pv` is the path view v1, merged into the unified retriever: an index of the texts of all
cross-passage paths (bridge with at most 60 facts). The best 15 paths for a question add their two facts
to the seed facts. The reader budget does not change (25 facts, 5 passages).

## 4. Planned tests

All intervals: 95% bootstrap, 5,000 draws, paired over questions.

**T1 (path view, planned).** `graph_qbranch_pv` minus `graph_qbranch` on the MuSiQue benchmark. Pass: the
interval is above 0. 2Wiki: no loss (the interval is not below 0).

**T2 (the self-test ranks structures, planned).** For each corpus, Spearman correlation between the
self-test accuracy (sets `agenda` and `random` together) and the benchmark accuracy, over the 10
structures. Pass: correlation of 0.7 or more on the two corpora. We also give the correlation without
`closed_book`, and for the set `other`.

**T3 (the self-test makes the decisions of view management, planned).** Eight decisions for each corpus.
Each decision compares a candidate B with an incumbent A.

| # | Incumbent A | Candidate B | Meaning |
|---|---|---|---|
| 1 | `graph_qbranch_noq` | `graph_qbranch` | keep the question index |
| 2 | `graph_openie` | `graph_qbranch` | question-driven build |
| 3 | `dense` | `graph_qbranch` | graph or passages, 5 passages |
| 4 | `dense` | `dense_k10` | a larger evidence budget |
| 5 | `graph_qbranch` | `graph_qbranch_plan` | path plan on the graph |
| 6 | `dense_plan` | `graph_qbranch_plan` | graph or passages, with the plan |
| 7 | `graph_qbranch` | `graph_qbranch_hist` | history graph |
| 8 | `graph_qbranch` | `graph_qbranch_pv` | create the path view |

Rule: "adopt B" when the paired interval of B minus A is above 0. "Reject B" when it is below 0. Else
"keep A". The self-test gives one decision, and the benchmark gives the reference decision with the same
rule. Result: the number of decisions that agree, and the number of opposite decisions (adopt against
reject). Pass: no opposite decision, and agreement for 12 or more of the 16 decisions.

**T4 (agenda items against random items, exploratory).** T2 and T3 with the set `agenda` only and with the
set `random` only.

**T5 (planner as a router, exploratory).** A classifier learns on the self-test which structure gives a
right answer for a question (the self-test has free labels). Input: the embedding of the question. On the
benchmark, the router sends each question to one of `graph_qbranch`, `dense_k10`, `dense_plan` and
`graph_qbranch_plan`. Compare with the best one structure, with a random choice of the same mix, and with
the oracle choice. We also give the mean number of reader calls.

## 5. What we do after the results

- T2 and T3 pass: the paper gets a section on label-free view management, with the path view as one
  candidate.
- T2 or T3 fails: the paper reports the failure and the gate numbers. Views stay as future work.
- T1 passes: we test selection of path patterns under a budget (agenda demand against frequency).
