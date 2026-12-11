# QBranch: plan for the isolation runs and the model-size runs (written 2026-12-10, before the runs)

Status: rules that I fixed before the first paid run of this set. Author: Aniruddha (with Claude).
Source: the meeting with Prof. Roy of 2026-11-27. The earlier results are in
`notes/2026-11-24-history-context-results.md`.

## 1. Decisions of the meeting

- The direction stays. Complete the experiments on all datasets and isolate the effect of history.
- Prof. Roy: steering is a type of prediction, not its opposite. From now on the notes use two terms:
  **prediction without steering** (the questions are checked against facts that no question steered) and
  **prediction with steering** (each build is checked against its own facts).
- Next steps: (1) all datasets, (2) isolate the gain: history questions or better passage understanding,
  (3) model sizes, (4) out-of-distribution data, (5) a LaTeX file for the results.
- Most experiments must be complete on 2026-12-14. The paper is due on 2026-12-22.

State of step 1 before this set: the history setting ran in full on news, MuSiQue and 2Wiki
(2026-11-24 and 2026-11-25). The setting "history and oracle" ran only on news.

## 2. Isolation of the gain (primary)

The history prompt shows two things: known facts and open questions. Two new builds show one of them.

- `qbranch_hist_f`: memory block with the 20 nearest known facts only. The prompt keeps the rule "do not
  write an open question that a known fact answers". No open question of memory is in the prompt.
- `qbranch_hist_q`: memory block with the 8 nearest open questions only. The prompt keeps the rules "answer
  a memory question if the passage answers it" and "do not repeat a memory question".
- All other text, the memory code, the batches, the models and the checker are those of `qbranch_hist`.

Stream: news (10 batches in date order). Rows: open slots of batches 1 to 8 with a later fact, up to
4,000 per build. Checker rule against name-only answers: as on 2026-11-24. Intervals: 95%, bootstrap
over entities, 5,000 draws.

Quantities, each as a difference against the zero-knowledge build (rows of `c2_qbranch_confirm.json`):

- **I1 (questions only), with steering:** gap of `qbranch_hist_q` − gap of `qbranch`, own facts.
- **I2 (facts only), with steering:** gap of `qbranch_hist_f` − gap of `qbranch`, own facts.
- **I3 and I4, without steering:** the same two differences with the facts of the zero-knowledge build
  (`--facts_from qbranch`).

Reading rules, fixed now:

- If I1 passes (interval excludes zero) and I2 does not, the gain of history comes from the open questions
  in the prompt.
- If I2 passes and I1 does not, the gain comes from the known facts (better passage understanding).
- If both pass, both parts contribute, and I report the two sizes.
- If I4 passes, known facts make the open questions better predictions without steering. This is the
  result that "better passage understanding" needs.
- I report every number, pass or fail.

Secondary: predicted rate, control rate, open slots per passage, stored facts, and the share of answered
predicted rows whose answering passage had the question in its prompt (zero by design for `qbranch_hist_f`).

## 3. Model size

- Stream: news. Settings: zero knowledge and history. One smaller and one larger build model than the
  current one (`deepseek/deepseek-v4.1-flash`). I choose the two models after a smoke test of 8 passages
  (failed outputs, tokens, cost per passage), before any C2 number exists for them.
- The checker, the embeddings and the prompts do not change. Each model gets its own build directories.
- For each model: zero-knowledge gap; history gap with steering (own facts); history gap without steering
  (facts of the zero-knowledge build of the same model).
- Reading: descriptive. One build per model and setting, so I report the three gaps with intervals and do
  not test a trend.

## 4. Other runs of this set

- Question answering with the history graph on MuSiQue and 2Wiki (1,000 questions each, the questions of
  the stored `graph_qbranch` answers, paired bootstrap). This is the task test of prediction with steering.
- Only if time and budget allow: the two memory arms on 2Wiki; history and oracle on 2Wiki and MuSiQue.
- Out-of-distribution data: a written survey of options, and one cheap measurement of how much the build
  model knows without the passage. No new dataset in this set.
- Not in this set: the prompt for novel questions that Prof. Roy proposed. It is a proposed next run.

## 5. Budget and stop rule

- Limit for this set: USD 60. Order: isolation on news, question answering, model size, then the optional
  runs. I stop the optional runs when the estimate passes the limit.
- One build per arm. No second prompt version after I see a result.

## 6. Limits known before the runs

- News from 2023 is in the training data of the build models.
- The two arms change the prompt length as well as its content.
- The facts-only arm can still change which facts the build stores (the model sees what memory has).
- One checker model. The hand checks are still open.
