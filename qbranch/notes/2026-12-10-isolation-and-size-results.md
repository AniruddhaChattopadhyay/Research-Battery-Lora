# QBranch: results of the isolation runs and the model-size runs (2026-12-10)

Status: results. Author: Aniruddha (with Claude). The rules are in
`notes/2026-12-10-isolation-and-size-plan.md`. I wrote them before the runs. Gap = fill rate of the predicted
questions − fill rate of the strict control, in points. Rows: open slots of batches 1 to 8 with a later
fact. Intervals: 95%, bootstrap over entities. The name-only rule applies.

Terms (meeting of 2026-11-27): **with steering** = a build against its own later facts. **Without
steering** = the questions of a build against the later facts of the zero-knowledge build.

## 1. Summary

1. **Isolation (news): the gain of history comes from the open questions in the prompt.** Questions only:
   +7.1 [+2.1, +12.8] over zero knowledge. Facts only: −1.3 [−3.6, +1.0]. Without steering, no arm
   passes. Known facts alone ("better passage understanding") give no gain on news.
2. **Isolation (2Wiki, optional run): each part alone gives about half of the full gain, and no part
   passes alone.** Questions only +2.1 [−0.1, +4.4], facts only +1.7 [−0.6, +3.9], full history +4.6
   [+2.3, +7.0].
3. **Model size (news): prediction without steering grows with the build model.** Zero-knowledge gap:
   −0.4 [−1.9, +1.1] (9B model), +2.9 [+1.3, +4.6] (current), +6.0 [+3.8, +8.0] (larger model).
   History does not add to the larger model.
4. **Question answering:** the history graph gives no gain on MuSiQue (+1.1 [−0.9, +3.1]) and 2Wiki
   (−0.1 [−1.3, +1.2]).
5. **History and oracle on 2Wiki (optional run) passes, also without steering:** +3.9 [+1.5, +6.4] over
   zero knowledge with unsteered facts. On news it did not pass. One stream; not planned as a test.
6. **The streams are in-distribution, and the gap is in answers that the model knows.** The build model
   answers 66% to 74% of the answered open questions with no passage. For answers that it does not know, the
   gap is near zero on all streams and for all three models (exploratory, section 6.1). So result 3 can be
   memory: of the +6.0 of the larger model, +5.0 is in answers that this model knows.

## 2. Isolation on news

| Build | Rows (entities) | Predicted | Control | Gap, with steering | Difference to zero knowledge | Gap, without steering | Difference to zero knowledge |
|---|---|---|---|---|---|---|---|
| Zero knowledge | 2,736 (888) | 11.0% | 8.1% | +2.9 [+1.3, +4.6] | | +2.9 [+1.3, +4.6] | |
| History (facts and questions) | 3,401 (834) | 17.0% | 9.0% | +7.9 [+4.8, +11.4] | +5.0 [+1.5, +8.7] | +1.7 [−0.2, +3.7] | −1.2 [−3.6, +1.4] |
| Questions only (`qbranch_hist_q`) | 3,549 (739) | 20.7% | 10.6% | +10.1 [+5.2, +15.6] | **I1: +7.1 [+2.1, +12.8]** | +3.9 [+0.4, +8.2] | I3: +1.0 [−3.0, +5.4] |
| Facts only (`qbranch_hist_f`) | 2,987 (945) | 10.4% | 8.7% | +1.6 [−0.1, +3.4] | **I2: −1.3 [−3.6, +1.0]** | +1.5 [−0.3, +3.4] | I4: −1.5 [−3.7, +0.8] |

- By the reading rule of the plan: I1 passes and I2 does not, so the gain comes from the open questions.
- Questions only − facts only: +8.4 [+3.3, +14.4]. Questions only − full history: +2.1 [−2.3, +6.6].
- New facts only: I1 +6.1 [+1.9, +11.2]; I2 −0.1 [−1.7, +1.6].
- In the questions-only build, 574 of 733 answered predicted rows (78%) had the question in the prompt of
  the answering passage (same count for full history: 438 of 577, 76%; this script matches by article
  title and applies the name-only rule, so the count differs a little from 431 of 592 of 2026-11-24).
  For facts only it is 0 by design.
- Open slots per passage: 3.10 (zero), 3.33 (history), 3.97 (questions only), 3.14 (facts only). Stored
  facts: 35,375, 35,203, 34,633, 35,058.

## 3. Isolation on 2Wiki (optional run; batches are random)

| Build | Rows | Predicted | Control | Gap, with steering | Difference | Gap, without steering | Difference |
|---|---|---|---|---|---|---|---|
| Zero knowledge | | 13.5% | 11.5% | +2.0 [+0.3, +3.8] | | | |
| History | | 19.2% | 12.5% | +6.7 [+4.9, +8.5] | +4.6 [+2.3, +7.0] | +2.9 [+1.0, +4.9] | +0.9 [−1.7, +3.4] |
| Questions only | 2,657 | 14.8% | 10.6% | +4.1 [+2.4, +5.9] | +2.1 [−0.1, +4.4] | +1.0 [−0.8, +2.7] | −1.1 [−3.4, +1.3] |
| Facts only | 2,229 | 16.4% | 12.7% | +3.7 [+1.9, +5.5] | +1.7 [−0.6, +3.9] | +4.1 [+2.5, +5.8] | +2.1 [−0.0, +4.1] |
| History and oracle | 2,456 | 23.0% | 13.4% | +9.6 [+7.7, +11.6] | +7.6 [+5.1, +10.0] | +5.9 [+4.0, +8.0] | +3.9 [+1.5, +6.4] |

- No single part passes on 2Wiki. The two estimates are about half of the full gain each.
- Facts only without steering is at the edge of zero (+2.1 [−0.0, +4.1]). On 2Wiki, known facts can help
  a little. This is the only sign of "better passage understanding" in the data.
- Questions only: 386 of 392 answered predicted rows had the question in the prompt of the answering
  passage.
- History and oracle − history (H2 on 2Wiki): +3.0 [+0.6, +5.3] (news: +1.3 [−1.5, +4.1]). Without the
  entities of the examples: +2.9 [+0.5, +5.2]. The examples alone changed nothing on 2Wiki (2026-11-18).

## 4. Model size on news

Smoke test of 8 passages chose the models before any C2 number: `qwen/qwen3.5-9b` (9B parameters, 8 of 8
outputs valid) and `deepseek/deepseek-v4-pro` (the larger model of the family of the current build model,
8 of 8). Rejected: `qwen/qwen3.8-27b` (7 of 8, slow), `qwen/qwen3.5-397b-a17b` (cost),
`mistralai/mistral-large-4-0` (provider error with reasoning off).

| Build model | Zero knowledge: predicted, control | Zero-knowledge gap | History gap, with steering | History gap, without steering | Open slots per passage | Facts |
|---|---|---|---|---|---|---|
| `qwen/qwen3.5-9b` | 5.1%, 5.5% | −0.4 [−1.9, +1.1] | +2.0 [−0.6, +4.8] | −0.1 [−1.7, +1.6] | 1.91 | 31,203 |
| `deepseek/deepseek-v4.1-flash` (current) | 11.0%, 8.1% | +2.9 [+1.3, +4.6] | +7.9 [+4.8, +11.4] | +1.7 [−0.2, +3.7] | 3.10 | 35,375 |
| `deepseek/deepseek-v4-pro` | 13.8%, 7.9% | +6.0 [+3.8, +8.0] | +4.8 [+2.2, +7.8] | +0.3 [−2.2, +3.0] | 3.03 | 37,969 |

History − zero knowledge, with steering: +2.4 [−0.3, +5.4] (9B), +5.0 [+1.5, +8.7] (current),
−1.1 [−3.9, +1.9] (larger). Without steering: +0.3 [−1.6, +2.4], −1.2 [−3.6, +1.4], −5.6 [−8.3, −3.0].

- The zero-knowledge gap grows with the model. The control rate is about the same for the current and the
  larger model (8.1%, 7.9%); the predicted rate rises (11.0% to 13.8%). New facts only, larger model:
  +3.7 [+2.1, +5.4].
- The 9B model writes fewer open questions (1.9 per passage) and they do not beat the control.
- With the larger model, history lowers the predicted rate (13.8% to 10.3%). A possible cause (not
  tested): the prompt forbids a repeat of a memory question, and the repeated questions are those that
  later documents answer.
- One build per model. The zero-knowledge rows of the current model are the fresh rows of 2026-11-19; the
  rows of the other models are a new sample of 4,000. Failed passages: 2 and 1 of 4,574 (9B), 0 (larger).

## 5. Question answering with the history graph

| Stream | Zero-knowledge graph | History graph | Difference (paired, 1,000 questions) | Recall@5 difference |
|---|---|---|---|---|
| MuSiQue | 64.3% | 65.4% | +1.1 [−0.9, +3.1] | +1.0 [−0.2, +2.2] |
| 2Wiki | 89.7% | 89.6% | −0.1 [−1.3, +1.2] | +0.8 [+0.1, +1.5] |
| News (300 questions, 2026-11-25) | 74.0% | 72.0% | −2.0 [−6.7, +2.7] | |

## 6. Out-of-distribution data

Measurement (`analysis/c2_closedbook.py`): for answered questions of the zero-knowledge rows, the build
model answers with no passage, and the judge compares with the answer of the later fact (300 rows each).

| Stream | Predicted questions, known closed-book | Control questions, known closed-book |
|---|---|---|
| News | 74% [69, 79] | 68% [63, 74] |
| MuSiQue | 69% [64, 74] | 73% [68, 78] |
| 2Wiki | 66% [61, 71] | 57% [51, 62] |

So the model already knows about two thirds of what the later documents say.

### 6.1 The gap in known and in not-known answers (exploratory, after the planned numbers)

All answered rows (`--n 100000 --tag all`). Each build model answers closed-book for its own rows. The two
parts add up to the gap. Intervals: bootstrap over entities.

| Build (zero knowledge) | Gap | Part in known answers | Part in not-known answers | Known share (predicted, control) |
|---|---|---|---|---|
| News, current model, batches 1 to 8 | +2.9 [+1.3, +4.6] | +2.6 [+1.2, +4.0] | +0.4 [−0.6, +1.4] | 72%, 66% |
| News, `deepseek-v4-pro`, batches 1 to 8 | +6.0 [+3.9, +8.0] | +5.0 [+3.3, +6.8] | +0.9 [−0.1, +2.0] | 74%, 66% |
| News, `qwen3.5-9b`, batches 1 to 8 | −0.4 [−1.9, +1.1] | −0.6 [−1.6, +0.4] | +0.1 [−1.0, +1.3] | 43%, 50% |
| News, current model, all batches | +2.6 [+1.0, +4.4] | +2.5 [+1.0, +4.0] | +0.2 [−0.7, +1.1] | 74%, 68% |
| 2Wiki, current model, all batches | +1.7 [+0.1, +3.3] | +2.3 [+0.9, +3.6] | −0.5 [−1.6, +0.6] | 66%, 57% |
| MuSiQue, current model, all batches | −0.4 [−1.9, +1.1] | −0.7 [−2.0, +0.7] | +0.3 [−0.6, +1.1] | 68%, 72% |

- No interval of the not-known part excludes zero. The gap, and its growth with the model, is in answers
  that the model gives with no passage.
- This does not show that the questions are useless: a model that knows an entity asks questions that have
  true answers. But these streams cannot separate a forecast from a memory.
- The larger model has the best not-known part (+0.9, at the edge of zero).

Log note: the 2Wiki runs of `runs/logs/c2_arm.sh` wrote over the news logs
`c2_build_qbranch_hist_q_*.log` and `c2_build_qbranch_hist_f_*.log`. The JSON outputs are complete.

Options for a stream that the model cannot know:

1. **News after the training cutoff.** C2 needs only a passage stream in date order, no question set.
   Sources: the Guardian Open Platform (full text, free key), GDELT (free; headlines and URLs, full text
   needs a second step). About 4,500 passages from October to December 2026. Real time order. Work: one
   to two days. Build and checks: about USD 6 per setting.
2. **Renamed entities.** Replace each entity name of the news stream with an invented name, in all
   passages. Cheap (one day). The closed-book share is the check that it works. Limit: the model can
   still know the event from the context.
3. **A generated fictional world.** PhantomWiki makes a fictional wiki corpus on demand. No time order,
   and the facts come from templates, so the open questions can be too regular.
4. **Updated real knowledge.** AntiLeakBench builds samples from Wikipedia changes after a cutoff date.
   It is made for question answering, not for a passage stream.

Proposal: option 1 as the main stream, option 2 as a fast control on the existing news stream.

## 7. Not done

- History and oracle on MuSiQue (about USD 10; the budget limit of the plan stopped it; the pool has only
  23 clean examples).
- The memory arms on MuSiQue.
- The prompt for novel questions that Prof. Roy proposed (proposed next run).
- The hand checks.

## 8. Costs

| Item | Cost (USD) |
|---|---|
| News: builds of the two memory arms | 6.84 |
| News: 9B model, two builds | 2.56 |
| News: larger model, two builds | 21.91 |
| 2Wiki: three builds | 10.89 |
| C2 checks of all new builds | about 7.5 |
| Question answering, closed-book measurement, smoke test | about 1.0 |
| **This set** | **about 51** |
| Project total | about 141 |

Files: `runs/multihoprag_nall/c2_iso_*.json`, `c2_size_*.json`, `build_qbranch_hist_f`,
`build_qbranch_hist_q`, `build_*_m-q9b`, `build_*_m-dspro`; `runs/2wikimultihopqa_nall/c2_iso_*.json`,
`c2_hist_H2.json`; `runs/*/c2_qbranch_confirm_closedbook.json`; `paper/results.tex`. Code:
`src/prompts.py`, `src/build.py`, `src/run_build.py` (`--model`), `analysis/c2_inprompt.py`,
`analysis/c2_closedbook.py`.
