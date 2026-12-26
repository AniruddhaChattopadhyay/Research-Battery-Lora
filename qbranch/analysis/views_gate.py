"""Free gate for the view-merge test (2026-12-23): retrieval only, no reader call.

Join modes of the graph retriever: "none" (no join), "view" (the join stays in one relation view),
"all" (one merged view, the system graph_qbranch), and "all" with the path view v1.
Output: passage recall for each mode, and numbers from the answer files that we have.

Example: uv run python analysis/views_gate.py --dataset musique
"""
import argparse
import collections
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import answer  # noqa: E402
import build  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402
import llm  # noqa: E402
import views  # noqa: E402
from graph import Graph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="musique")
ap.add_argument("--k", type=int, default=12)
a = ap.parse_args()

qs, ps = data.load(a.dataset, None)
run_dir = os.path.join(llm.ROOT, "runs", "%s_nall" % a.dataset)
g = Graph(build.load_records(os.path.join(run_dir, "build_qbranch")), "qbranch")
view_of, groups = views.relation_views(g, a.k)
out = {"relations": len({f["r"] for f in g.facts}), "facts": len(g.facts),
       "views": [{"facts": sum(n for _, n in gr), "relations": len(gr), "top": [r for r, _ in gr[:6]]} for gr in groups]}
for v in out["views"]:
    print(v)

# Share of the join pairs (two facts of different passages with a shared entity, no hub) that cross views.
cross = total = 0
for e, fids in g.adj.items():
    if not e or len(fids) > 60:
        continue
    for x, y in itertools.combinations(fids, 2):
        if g.facts[x]["pid"] != g.facts[y]["pid"]:
            total += 1
            cross += view_of[x] != view_of[y]
out["join_pairs"] = total
out["join_pairs_cross_view"] = cross
print("join pairs", total, "cross-view share %.3f" % (cross / total))

# Questions where the graph links all gold passages (the same rule as the gate of 2026-12-20).
ents = collections.defaultdict(set)
for f in g.facts:
    ents[f["pid"]] |= {f["s_norm"], f["o_norm"]}


def linked(gp):
    gp = list(gp)
    if len(gp) < 2:
        return False
    comp = {p: p for p in gp}

    def find(x):
        while comp[x] != x:
            x = comp[x]
        return x
    for x, y in itertools.combinations(gp, 2):
        if any(e and len(g.adj[e]) <= 60 for e in ents[x] & ents[y]):
            comp[find(x)] = find(y)
    return len({find(p) for p in gp}) == 1


is_linked = np.array([linked(q["gold_pids"]) for q in qs])
qvecs = answer.embed_queries([q["question"] for q in qs])
base = answer.GraphRetriever(g, ps, use_questions=True)
modes = {"none": answer.GraphRetriever(g, ps, True, share=base, join="none"),
         "view": answer.GraphRetriever(g, ps, True, share=base, join="view", view_of=view_of),
         "all": base,
         "all_pv": answer.GraphRetriever(g, ps, True, share=base, path_view=True)}
pids = {}
out["recall"] = {}
for name, r in modes.items():
    pids[name] = [[p["pid"] for p in r.retrieve(qvecs[i])[1]] for i in range(len(qs))]
    rec = np.array([evaluate.recall(q["gold_pids"], pp) or 0 for q, pp in zip(qs, pids[name])])
    out["recall"][name] = {"recall": rec.mean(), "all_gold": (rec > 0.999).mean(),
                           "recall_linked": rec[is_linked].mean(), "all_gold_linked": (rec[is_linked] > 0.999).mean(),
                           "same_passages_as_all": None}
for name in modes:
    out["recall"][name]["same_passages_as_all"] = np.mean([set(x) == set(y) for x, y in zip(pids[name], pids["all"])])
    print(name, {k: round(float(v), 3) for k, v in out["recall"][name].items()})

# Numbers from the answer files.
R = {}
for f in os.listdir(os.path.join(run_dir, "answers")):
    R[f[:-6]] = {r["qid"]: r for r in map(json.loads, open(os.path.join(run_dir, "answers", f)))}


def acc(s, ids):
    return round(100 * float(np.mean([R[s][i]["judge"] for i in ids])), 1)


sets = {"all": [q["qid"] for q in qs], "linked": [q["qid"] for q, L in zip(qs, is_linked) if L],
        "not_linked": [q["qid"] for q, L in zip(qs, is_linked) if not L]}
if a.dataset == "musique":
    for h in ("2hop", "3hop", "4hop"):
        sets[h] = [q["qid"] for q in qs if q["qid"].startswith(h)]
        sets[h + "_linked"] = [q["qid"] for q, L in zip(qs, is_linked) if L and q["qid"].startswith(h)]
out["answers"] = {}
for name, ids in sets.items():
    row = {"n": len(ids)}
    for s in ("graph_qbranch", "graph_qbranch_pv", "graph_qbranch_plan", "graph_qbranch_plan_noanchor", "dense_plan"):
        if s in R and ids:
            row[s] = acc(s, ids)
    out["answers"][name] = row
    print(name, row)

# How often the best 15 view paths have a gold pair of passages (linked questions).
pv = modes["all_pv"]
hit = n = 0
for i, q in enumerate(qs):
    if not is_linked[i]:
        continue
    n += 1
    gold = set(q["gold_pids"])
    for j in np.argsort(-pv.V.scores(qvecs[i]))[:15]:
        x, y = pv.paths[j]
        if {g.facts[x]["pid"], g.facts[y]["pid"]} <= gold:
            hit += 1
            break
out["top15_paths_with_gold_pair"] = [hit, n]
print("best 15 paths have a gold pair:", hit, "of", n)
json.dump(out, open(os.path.join(run_dir, "views_gate.json" if a.k == 12 else "views_gate_k%d.json" % a.k), "w"), indent=1, default=float)
print("cost", llm.usage_report()["total_cost_usd"])
