"""Tests V1 to V5 of notes/2026-12-23-view-merge-plan.md, from the answer files.

Example: uv run python analysis/views_eval.py --dataset musique
Output: runs/<dataset>_nall/views_eval.json
"""
import argparse
import collections
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import build  # noqa: E402
import data  # noqa: E402
import llm  # noqa: E402
from graph import Graph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="musique")
a = ap.parse_args()
run_dir = os.path.join(llm.ROOT, "runs", "%s_nall" % a.dataset)
qs, _ = data.load(a.dataset, None)
g = Graph(build.load_records(os.path.join(run_dir, "build_qbranch")), "qbranch")
ents = collections.defaultdict(set)
for f in g.facts:
    ents[f["pid"]] |= {f["s_norm"], f["o_norm"]}


def linked(gp):
    """The graph links all gold passages through shared entities (no hub)."""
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


L = np.array([linked(q["gold_pids"]) for q in qs])
SYS = ["graph_qbranch_sep", "graph_qbranch_sepfill", "graph_qbranch_rv", "graph_qbranch", "graph_qbranch_pv",
       "graph_qbranch_sep_plan_noanchor", "graph_qbranch_plan_noanchor", "graph_qbranch_plan", "dense", "dense_plan"]
J, FULL = {}, {}
for s in SYS:
    p = os.path.join(run_dir, "answers", s + ".jsonl")
    if os.path.exists(p):
        rows = {r["qid"]: r for r in map(json.loads, open(p))}
        J[s] = np.array([float(rows[q["qid"]]["judge"]) for q in qs])
        FULL[s] = np.array([float((rows[q["qid"]]["recall"] or 0) > 0.999) for q in qs])
rng = np.random.default_rng(0)
draws = rng.integers(0, len(qs), (5000, len(qs)))


def diff(x, y, mask=None):
    """Mean of x minus y in points, with a 95% paired bootstrap interval."""
    d = (x - y) * 100
    if mask is None:
        b = d[draws].mean(1)
        return [round(float(d.mean()), 1)] + [round(float(v), 1) for v in np.percentile(b, [2.5, 97.5])]
    m = mask[draws]
    b = (d[draws] * m).sum(1) / np.maximum(m.sum(1), 1)
    return [round(float(d[mask].mean()), 1)] + [round(float(v), 1) for v in np.percentile(b, [2.5, 97.5])]


out = {"n": len(qs), "linked": int(L.sum()),
       "accuracy": {s: {"all": round(100 * J[s].mean(), 1), "linked": round(100 * J[s][L].mean(), 1),
                        "other": round(100 * J[s][~L].mean(), 1), "all_gold": round(100 * FULL[s].mean(), 1),
                        "all_gold_linked": round(100 * FULL[s][L].mean(), 1)} for s in J}}
TESTS = [("V1", "graph_qbranch", "graph_qbranch_sep"), ("V2", "graph_qbranch", "graph_qbranch_rv"),
         ("V1fill", "graph_qbranch", "graph_qbranch_sepfill"),
         ("V1b", "graph_qbranch_rv", "graph_qbranch_sep"),
         ("V4", "graph_qbranch_plan_noanchor", "graph_qbranch_sep_plan_noanchor"),
         ("V4b", "graph_qbranch_plan", "graph_qbranch_plan_noanchor"), ("V5", "graph_qbranch_pv", "graph_qbranch")]
out["tests"] = {}
for name, x, y in TESTS:
    if x in J and y in J:
        d = (J[x] - J[y]) * 100
        b = draws
        gap = (d[b] * L[b]).sum(1) / np.maximum(L[b].sum(1), 1) - (d[b] * ~L[b]).sum(1) / np.maximum((~L[b]).sum(1), 1)
        out["tests"][name] = {"x": x, "y": y, "all": diff(J[x], J[y]), "linked": diff(J[x], J[y], L),
                              "other": diff(J[x], J[y], ~L),
                              "linked_minus_other": [round(float(d[L].mean() - d[~L].mean()), 1)] +
                              [round(float(v), 1) for v in np.percentile(gap, [2.5, 97.5])]}
for s, v in out["accuracy"].items():
    print("%-34s" % s, v)
for k, v in out["tests"].items():
    print(k, json.dumps(v))
json.dump(out, open(os.path.join(run_dir, "views_eval.json"), "w"), indent=1)
