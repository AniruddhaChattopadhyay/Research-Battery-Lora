# View merge: results (2026-12-23)

Plan and rules: `notes/2026-12-23-view-merge-plan.md`. Code: `src/views.py` (relation views),
`src/answer.py` (parameter `join` of `GraphRetriever`), `src/run_answer.py` (systems `graph_qbranch_sep`,
`graph_qbranch_rv`), `analysis/views_gate.py`, `analysis/views_eval.py`. Result files:
`runs/<dataset>_nall/views_gate.json`, `views_eval.json`, and the new files in `answers/`.

## 1. Summary

Differences in points of judge accuracy, 95% paired bootstrap interval, 1,000 questions for each corpus.
"Linked" = the graph links all gold passages of the question (367 questions on MuSiQue, 495 on 2Wiki).

| Test | MuSiQue | 2Wiki | Pass mark | Result |
|---|---|---|---|---|
| V1: merged minus no join, all questions | +1.1 [−0.8, +3.0] | +4.3 [+2.6, +6.0] | above 0 on the two corpora | fail (2Wiki alone passes) |
| V2: merged minus separate views, all questions | +1.1 [−0.8, +2.9] | +2.6 [+1.1, +4.1] | above 0 on the two corpora | fail (2Wiki alone passes) |
| V3: V1 on the linked questions | +4.1 [+0.9, +7.2] | +7.5 [+4.6, +10.4] | above 0 on the two corpora | pass |
| V3: V2 on the linked questions | +4.6 [+1.6, +7.8] | +3.6 [+1.1, +6.1] | above 0 on the two corpora | pass |
| V1 with the filled control (exploratory), all questions | −0.1 [−2.0, +1.8] | +4.4 [+2.8, +6.1] | none | 2Wiki only |
| V1 with the filled control, linked questions | +3.0 [0.0, +6.1] | +7.7 [+4.7, +10.7] | none | 2Wiki clear, MuSiQue at the limit |
| V4: V1 under the path plan, no anchors | +0.9 [−0.9, +2.7] | −0.8 [−2.0, +0.4] | none | no gain |
| V5: offline path view minus merged | −0.7 [−2.2, +0.8] | 0.0 [−0.9, +1.0] | (T1) | no gain |

## 2. Accuracy and retrieval

| Join | MuSiQue all | linked | all gold found | 2Wiki all | linked | all gold found |
|---|---|---|---|---|---|---|
| None (`graph_qbranch_sep`) | 63.2 | 70.6 | 38.3 | 85.4 | 77.8 | 55.9 |
| None, filled to 25 facts (`graph_qbranch_sepfill`) | 64.4 | 71.7 | 38.7 | 85.3 | 77.6 | 55.8 |
| In one view (`graph_qbranch_rv`) | 63.2 | 70.0 | 38.1 | 87.1 | 81.6 | 64.8 |
| Between all views (`graph_qbranch`) | 64.3 | 74.7 | 41.9 | 89.7 | 85.3 | 80.5 |
| And the offline path view (`graph_qbranch_pv`) | 63.6 | 74.9 | 41.2 | 89.7 | 85.7 | 85.8 |
| Path plan, no anchors, no join | 69.5 | 74.9 | 69.3 | 89.7 | 85.9 | 95.2 |
| Path plan, no anchors, merged | 70.4 | 76.8 | 70.6 | 88.9 | 84.6 | 99.3 |
| Path plan with anchors, merged | 68.5 | 76.6 | 70.9 | 88.9 | 84.8 | 99.3 |

## 3. What the numbers show

1. **The merge helps where the graph links the evidence.** On the linked questions the merged graph is
   above separate views on the two corpora. On the other questions the difference is −0.6 [−3.1, +1.8]
   (MuSiQue) and +1.2 [−0.6, +3.0] (2Wiki) for V1.
2. **Over all questions the result depends on the corpus.** The graph links the gold passages for 50% of
   the 2Wiki questions and 37% of the MuSiQue questions. The planned test on all questions fails as a joint
   test.
3. **The gain comes from the join between views.** On MuSiQue a join in one view gives no gain over no
   join. On 2Wiki it gives +1.7 [+0.4, +3.0], less than half of the full gain.
4. **The answer method decides if the merge matters.** With the path plan (one retrieval for each hop), the
   gain goes away. The plan does the join in its own steps.
5. **A join at query time is sufficient.** The offline path view adds no accuracy. The anchors of the plan
   (a symbolic join at query time) give −1.9 [−3.5, −0.3] on MuSiQue and 0.0 [−0.7, +0.7] on 2Wiki.

## 4. Limits

- The system with no join gives a little less evidence to the reader (2Wiki: 4.7 passages against 4.8).
  The filled control (added after the first results, on the advice of a review) corrects this. With it,
  the MuSiQue gain on the linked questions is at the limit (+3.0 [0.0, +6.1]). The contrast with separate
  views (V2) has equal evidence and is the safer result.
- V2, gain on the linked questions minus gain on the other questions: +5.6 [+1.7, +9.5] on MuSiQue,
  +2.1 [−1.0, +5.0] on 2Wiki. Thus "the gain is on the linked questions" is clear on MuSiQue only.
- V4 on the linked MuSiQue questions is +1.9 [−1.3, +5.1]. This does not exclude a gain under the plan.
  The cause ("the plan does the join") is not tested.

- The definition of a view (12 groups of relations from k-means) is ours. A definition by topic or source
  is not tested. With 6 and 24 groups, only retrieval was measured (free gate).
- The "no join" system removes a part of the retriever, so a loss is not a surprise. The useful facts are
  where the gain is (linked questions) and that it goes away under the plan.
- One run for each configuration. The intervals cover the question sample only.

## 5. Cost

About USD 3.4 (MuSiQue 1.38 and 0.13, 2Wiki 1.74 and 0.19). Views work in total: about USD 12.
