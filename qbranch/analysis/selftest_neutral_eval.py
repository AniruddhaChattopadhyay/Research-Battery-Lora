"""T2 and T3 for the graph-free self-test (analysis/selftest_neutral.py). Exploratory.
Usage: uv run python analysis/selftest_neutral_eval.py musique"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selftest_eval as E  # noqa: E402

ds = sys.argv[1]
run_dir = os.path.join(E.llm.ROOT, "runs", ds + "_nall")
B, S = E.load(os.path.join(run_dir, "answers")), E.load(os.path.join(run_dir, "answers_selftest_neutral"))
bq, sq = sorted(B["dense"]), sorted(S["dense"])
ba = {s: round(100 * np.mean([B[s][q]["judge"] for q in bq]), 1) for s in E.SYSTEMS}
sa = {s: round(100 * np.mean([S[s][q]["judge"] for q in sq]), 1) for s in E.SYSTEMS}
rng = np.random.default_rng(0)
rhos = []
for _ in range(2000):
    qb, qs_ = rng.choice(bq, len(bq)), rng.choice(sq, len(sq))
    rhos.append(E.spearman([np.mean([B[s][q]["judge"] for q in qb]) for s in E.SYSTEMS],
                           [np.mean([S[s][q]["judge"] for q in qs_]) for s in E.SYSTEMS]))
nc = [s for s in E.SYSTEMS if s != "closed_book"]
out = {"n": len(sq), "benchmark_acc": ba, "selftest_acc": sa,
       "spearman": round(E.spearman(list(ba.values()), list(sa.values())), 2),
       "interval": [round(float(np.percentile(rhos, 2.5)), 2), round(float(np.percentile(rhos, 97.5)), 2)],
       "spearman_no_closed_book": round(E.spearman([ba[s] for s in nc], [sa[s] for s in nc]), 2), "decisions": {}}
agree = opposite = 0
for a, b in E.DECISIONS:
    db, ds_ = E.decide(B, bq, a, b), E.decide(S, sq, a, b)
    out["decisions"][b + " vs " + a] = {"benchmark": db, "selftest": ds_}
    agree += db[0] == ds_[0]
    opposite += {db[0], ds_[0]} == {"adopt", "reject"}
out["agree"], out["opposite"] = agree, opposite
json.dump(out, open(os.path.join(run_dir, "selftest_neutral_eval.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
