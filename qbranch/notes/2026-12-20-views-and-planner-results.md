# Views and planner: results (2026-12-20)

Plan and rules: `notes/2026-12-20-views-and-planner-plan.md`. Code: `src/answer.py` (`graph_paths`, path
view), `src/run_answer.py` (`--questions`, `--tag`, system `graph_qbranch_pv`), `analysis/selftest_make.py`,
`analysis/selftest_eval.py`, `analysis/selftest_neutral.py`, `analysis/selftest_neutral_eval.py`.
Result files: `runs/<dataset>_nall/selftest.json`, `answers_selftest/`, `selftest_eval.json`, and for MuSiQue
`selftest_neutral.json`, `answers_selftest_neutral/`, `selftest_neutral_eval.json`.

## 1. Summary

| Test | MuSiQue | 2Wiki | Pass mark | Result |
|---|---|---|---|---|
| T1: path view minus unified graph (points) | −0.7 [−2.2, +0.8] | 0.0 [−0.9, +1.0] | above 0 on MuSiQue | fail |
| T2: Spearman, self-test against benchmark, 10 structures | 0.14 [−0.10, +0.37] | 0.78 [0.61, 0.92] | 0.7 on the two corpora | fail (2Wiki alone passes) |
| T3: decisions that agree (opposite) | 2 of 8 (1) | 7 of 8 (0) | 12 of 16, no opposite | fail (2Wiki alone passes) |
| T5: router minus the best structure (points) | −4.2 [−6.8, −1.6] | −1.2 [−2.6, +0.2] | exploratory | no gain |

## 2. What the numbers show

1. **The path view does not help.** The gate gave a ceiling of 4.9 points on MuSiQue, because the graph
   links the gold passages for only 37% of the questions. The view raises passage recall on 2Wiki
   (+2.0 points) but not accuracy.
2. **The self-test prefers the build that its items come from.** MuSiQue, items from the QBranch graph:
   QBranch graph 94.8, plain-triple graph 85.0 (difference +9.8 [+7.0, +12.7]). Items from the plain-triple
   graph: 85.5 against 92.5 (−7.0 [−12.0, −2.5]). Benchmark: +3.6 [+1.1, +6.0].
3. **The one opposite decision** is the path plan on MuSiQue: the benchmark adopts it (+4.2), and the
   self-test rejects it (−3.2). The self-test has two-hop questions that one retrieval call can answer.
4. **A self-test with no graph (exploratory, MuSiQue, 368 items) has no bias and no signal.** All retrieval
   structures have 95.9% to 98.6%. Spearman 0.30 [−0.06, +0.66]. It adopts no candidate, and 4 of 8
   decisions agree.
5. **Agenda items are not better than random items** (T4): Spearman 0.30 against 0.10 on MuSiQue, and 0.75
   against 0.74 on 2Wiki.
6. **Router:** MuSiQue 66.4, random choice with the same mix 66.5, best structure 70.6, oracle 82.8. The
   same router with benchmark labels (half of the questions) gets +2.4 [−0.2, +5.2] on the other half.

7. **The number of hops is not the cause (exploratory, added after the results).** On the 518 two-hop
   MuSiQue questions only, Spearman is 0.15 [−0.25, +0.50], and 2 of 8 decisions agree (1 opposite).
8. **2Wiki has the same bias.** The self-test puts the QBranch graph 6.5 points above the plain-triple
   graph; the benchmark says 2.6. The agreement on 2Wiki can be there because the bias and the truth have
   the same direction.

## 3. Reading

- C3 in its first form ("keep a view only when it helps on the inferred questions") does not hold as a
  general rule. It holds on 2Wiki, where the benchmark questions are short paths over a clean schema, as
  the self-test items are. This explanation is not tested.
- The failure has the same form as the steering result: the system agrees with questions that it made.
- The next candidate for a label-free objective: open questions that a later passage filled. The question
  text comes from one passage and the answer from another passage, so the item is not a path of the graph.
  Not tested.

## 4. Self-test sizes

| Corpus | Set | Candidate paths | Valid items | Kept |
|---|---|---|---|---|
| MuSiQue | agenda | 1,200 | 826 | 400 |
| MuSiQue | random | 600 | 375 | 200 |
| MuSiQue | other | 600 | 342 | 200 |
| 2Wiki | agenda | 843 | 673 | 400 |
| 2Wiki | random | 600 | 419 | 200 |
| 2Wiki | other | 600 | 418 | 200 |

The 2Wiki agenda set has 843 candidates, because the rule "one item for each bridge entity" left no more.

## 5. Cost and run notes

- Cost: about USD 9 (the sum of the cost fields; one run was stopped by the 2-hour limit of the tool and
  restarted from the cache, so its part is an estimate).
- One run for each configuration. The intervals cover the question sample only.
- The paper has the results in Section 6.6 and Appendix D.
