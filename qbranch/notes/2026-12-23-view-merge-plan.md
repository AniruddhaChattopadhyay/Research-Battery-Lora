# View merge: plan and rules (2026-12-23)

Source of the task: the research meeting of 2026-12-20 (notes by Gemini). The hypothesis from the meeting:
one view that holds combined relations answers multi-hop questions better than separate views. Prof. Roy
compared the merge to a database join and asked for the join as near to inference time as possible. He also
said that the answer method (panel c) must not decide the result.

We wrote this note before the paid runs. Section 2 gives the numbers that we had before the runs.

## 1. Our reading of the terms

- **View.** A view is the set of facts of one group of relations (for example "cast", "family", "location").
  The groups come from k-means (k = 12) on the embeddings of the relation names. No task label is used.
  Code: `src/views.py`.
- **Merge (join).** Two facts of different passages that share an entity are joined. In the retriever, the
  one-hop expansion over shared entities is this join. It runs at query time.
- **Four levels of merge**, with the same reader budget (25 facts, 5 passages):

| Level | System | Join |
|---|---|---|
| 0 | `graph_qbranch_sep` (new) | none: each fact stands alone |
| 1 | `graph_qbranch_rv` (new) | only in one view (separate views) |
| 2 | `graph_qbranch` | between all views, at query time (merged view) |
| 3 | `graph_qbranch_pv` | level 2 and a path view made offline (test T1 of 2026-12-20) |

This reading is ours. The notes of the meeting do not define a view. A second reading (one view for each
topic or source) is not tested.

Note on the test T1 of 2026-12-20: it compared level 3 with level 2. Level 2 already has the join. Thus T1
did not test "merged against separate". This plan adds levels 0 and 1.

## 2. Gate (free, retrieval only; `analysis/views_gate.py`)

Share of questions with all gold passages in the 5 passages:

| Level | MuSiQue, all | MuSiQue, linked (367) | 2Wiki, all | 2Wiki, linked (495) |
|---|---|---|---|---|
| 0, no join | 38.3 | 54.5 | 55.9 | 60.0 |
| 1, join in one view | 38.1 | 57.8 | 64.8 | 75.6 |
| 2, join between all views | 41.9 | 69.5 | 80.5 | 93.9 |
| 3, and the offline path view | 41.2 | 68.1 | 85.8 | 96.0 |

"Linked" = the graph links all gold passages of the question through shared entities.

- 61% of the join pairs on MuSiQue cross two views (35% on 2Wiki, where k-means gave unequal groups).
- With k = 6 and k = 24 on MuSiQue, level 1 gives 40.1 and 37.4 (all questions).
- The best 15 paths of the path view have a gold pair for 242 of 367 linked questions (MuSiQue) and 456 of
  495 (2Wiki).
- Answer files that we have, MuSiQue: path plan with anchors 68.5, without anchors 70.4. The anchor is a
  symbolic join in the plan method. It does not help.

The gate shows a gain in recall from the merge. Accuracy is not known. The paid runs measure accuracy.

## 3. Planned tests

All intervals: 95% bootstrap, 5,000 draws, paired over questions. Judge accuracy, 1,000 questions for each
corpus.

**V1 (merged against no join, planned).** `graph_qbranch` minus `graph_qbranch_sep`. Pass: the interval is
above 0 on MuSiQue and on 2Wiki.

**V2 (merged against separate views, planned).** `graph_qbranch` minus `graph_qbranch_rv`. Pass: the interval
is above 0 on MuSiQue and on 2Wiki.

**V3 (where the gain is, planned).** V1 and V2 on the linked questions and on the other questions. The
hypothesis says that the gain is on the linked questions. Pass: the interval on the linked questions is
above 0 on the two corpora. We also give the difference of the two gains.

**V4 (answer method, planned).** The same contrast under the path plan, with no anchors:
`graph_qbranch_plan_noanchor` minus `graph_qbranch_sep_plan_noanchor`. No pass mark. The plan makes one
retrieval for each hop, so it can do the join itself. We report if the gain of V1 stays.

**V5 (offline against query time).** Level 3 minus level 2. This is T1 (−0.7 on MuSiQue, 0.0 on 2Wiki). No
new run.

Guard for the claim: level 0 removes a part of the retriever, so a loss is not a surprise. The paper must
say that the expansion is the join, and must give V3 and V4 with V1.

## 4. Runs

- MuSiQue: `graph_qbranch_sep`, `graph_qbranch_rv`, `graph_qbranch_sep_plan_noanchor`.
- 2Wiki: the same three, and `graph_qbranch_plan_noanchor` (we do not have it for 2Wiki).
- One run for each configuration. Estimated cost: below USD 5.
- Experiments stop at the end of this week (decision of the meeting).
