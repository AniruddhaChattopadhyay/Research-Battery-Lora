# Speaker notes: update of 20 December 2026

Page: "QBranch Full-Run Results" (https://claude.ai/artifact/Sp7UFSTVhwYQjG65qNBXJF). Time: about 6 minutes.
Show the top block first, then Section 17, then the two new questions in Section 16.

## 1. Opening (30 seconds)

- "There are two updates. The paper draft is complete, and I did a first test of the views idea."
- "The views result is negative. I think it is useful, and it fits the story of the paper."

## 2. Paper status (1 minute) — top block, first item

- "The draft has nine pages, an appendix and the checklist. The deadline is 8 January."
- "I made the three changes that you asked for. The system is OQAG in the paper. The title is the 'unseen facts' title. The text says 'corpus', not 'stream'."
- "There is no free page. Each new result needs a cut."

## 3. Why I did a check before I built views (1 minute) — Section 17, "The gate"

- "Before I built a view, I measured how much a view can add. This used answer files that we had, so it was free."
- "2Wiki has no room: the graph gets 89.7 and the gold passages get 91.9."
- "MuSiQue has room, but not for a view over graph paths. The graph links the gold passages for only 37% of the questions, and it is right on three quarters of those. The ceiling is about 5 points."

## 4. Test 1: the path view (30 seconds) — first row of the table

- "The view stores each two-fact path across passages as one item."
- "Result: minus 0.7 points on MuSiQue and zero on 2Wiki. The view cannot repair links that the graph does not have."

## 5. Tests 2 and 3: can the system choose its structure with no labels? (2 minutes) — rows 2 and 3, then the large table

- "This is the idea under views: keep a view only when it helps on the system's own questions."
- "The system wrote a self-test: two-hop questions from its own graph, 800 for each corpus. It kept a question only when its reader got the answer from the two source passages."
- "Then I asked: does the self-test rank ten structures in the same order as the benchmark? And does it make the same eight keep-or-adopt decisions?"
- "On 2Wiki, yes. The correlation is 0.78, and 7 of 8 decisions agree."
- "On MuSiQue, no. The correlation is 0.14, 2 of 8 decisions agree, and one decision is opposite."
- "The pass mark was for the two corpora together. So the planned test fails."

Point at the large table, columns 2 and 3:

- "This is the cause. With questions from our graph, our graph is 9.8 points above the plain-triple graph. With questions from the plain-triple graph, the order reverses: minus 7. The benchmark says plus 3.6."
- "So the self-test prefers the build that its questions come from."
- "I made a third self-test from passages only, with no graph. It has no bias, but all structures get 96 to 99 percent. It is too easy to select anything."

## 6. The reading (45 seconds)

- "This has the same form as the steering result. A system that tests itself on questions that it made measures agreement with itself."
- "2Wiki has the same bias: 6.5 points in the self-test against 2.6 on the benchmark. It can agree there only because the bias and the truth have the same direction. I did not separate these."
- "The router gives no gain: 66.4 against 66.5 for a random choice."

## 7. Decisions that I need (1 minute) — Section 16, last two questions

1. "Name and title. The paper says OQAG because it had no branching. Section 6.6 now tests one view. Does the name stay?"
2. "One more self-test. The candidate is open questions that a later passage filled. The question comes from one passage and the answer from another, so it is not a path of the graph. Cost: about 5 dollars and half a day. Do we run it?"
3. "The planner agent is not built. With these results, I propose that it stays as future work."

## If someone asks

- **"Is the hop count the problem on MuSiQue?"** No. On the 518 two-hop MuSiQue questions only, the correlation is 0.15.
- **"Are agenda questions better than random paths?"** No. 0.30 against 0.10 on MuSiQue, 0.75 against 0.74 on 2Wiki.
- **"Is there room for a router with labels?"** Little. With benchmark labels on half of MuSiQue, the gain is +2.4 [−0.2, +5.2].
- **"How many runs?"** One for each configuration. The intervals cover the question sample only.
- **"Cost?"** About USD 9 for this set. The project total is about USD 150.
- **"Is the code in the repo?"** Not yet. The changes are local and not committed.
