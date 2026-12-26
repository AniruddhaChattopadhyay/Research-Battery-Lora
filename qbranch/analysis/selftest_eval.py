"""Tests T2 to T5 of notes/2026-12-20-views-and-planner-plan.md.

T2: Spearman correlation between self-test accuracy and benchmark accuracy over the structures.
T3: the eight decisions of view management, by the self-test and by the benchmark.
T4: T2 and T3 for each item set (agenda, random, other).
T5: a router that learns on the self-test and chooses a structure for each benchmark question.

Usage: uv run python analysis/selftest_eval.py musique
Output: runs/<dataset>_nall/selftest_eval.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import answer  # noqa: E402
import llm  # noqa: E402

SYSTEMS = ["closed_book", "dense", "dense_k10", "graph_openie", "graph_qbranch_noq", "graph_qbranch",
           "graph_qbranch_hist", "dense_plan", "graph_qbranch_plan", "graph_qbranch_pv"]
DECISIONS = [("graph_qbranch_noq", "graph_qbranch"), ("graph_openie", "graph_qbranch"), ("dense", "graph_qbranch"),
             ("dense", "dense_k10"), ("graph_qbranch", "graph_qbranch_plan"), ("dense_plan", "graph_qbranch_plan"),
             ("graph_qbranch", "graph_qbranch_hist"), ("graph_qbranch", "graph_qbranch_pv")]
ROUTE = ["graph_qbranch", "dense_k10", "dense_plan", "graph_qbranch_plan"]


def load(d):
    out = {}
    for s in SYSTEMS:
        out[s] = {r["qid"]: r for r in map(json.loads, open(os.path.join(d, s + ".jsonl")))}
    return out


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return [round(100 * float(d.mean()), 1), round(100 * float(np.percentile(b, 2.5)), 1),
            round(100 * float(np.percentile(b, 97.5)), 1)]


def rank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in set(x.tolist()):  # mean rank for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def decide(R, qids, a, b):
    ci = boot(np.array([float(R[b][q]["judge"]) - float(R[a][q]["judge"]) for q in qids]))
    return ("adopt" if ci[1] > 0 else "reject" if ci[2] < 0 else "keep"), ci


def main(ds):
    run_dir = os.path.join(llm.ROOT, "runs", ds + "_nall")
    B, S = load(os.path.join(run_dir, "answers")), load(os.path.join(run_dir, "answers_selftest"))
    items = json.load(open(os.path.join(run_dir, "selftest.json")))
    bq = sorted(B["dense"])
    sets = {"agenda+random": [i["qid"] for i in items if i["set"] != "other"]}
    for k in ("agenda", "random", "other"):
        sets[k] = [i["qid"] for i in items if i["set"] == k]
    out = {"benchmark_acc": {s: round(100 * np.mean([B[s][q]["judge"] for q in bq]), 1) for s in SYSTEMS},
           "selftest_acc": {}, "selftest_recall": {}, "T2": {}, "T3": {}}
    bench_dec = {b + " vs " + a: decide(B, bq, a, b) for a, b in DECISIONS}
    out["T3"]["benchmark"] = bench_dec
    for name, qids in sets.items():
        acc = {s: round(100 * np.mean([S[s][q]["judge"] for q in qids]), 1) for s in SYSTEMS}
        out["selftest_acc"][name] = acc
        out["selftest_recall"][name] = {s: round(100 * np.mean([S[s][q]["recall"] or 0 for q in qids]), 1) for s in SYSTEMS}
        ba, sa = [out["benchmark_acc"][s] for s in SYSTEMS], [acc[s] for s in SYSTEMS]
        rng = np.random.default_rng(0)
        rhos = []
        for _ in range(2000):  # bootstrap of the questions on both sides
            qb, qs_ = rng.choice(bq, len(bq)), rng.choice(qids, len(qids))
            rhos.append(spearman([np.mean([B[s][q]["judge"] for q in qb]) for s in SYSTEMS],
                                 [np.mean([S[s][q]["judge"] for q in qs_]) for s in SYSTEMS]))
        nc = [s for s in SYSTEMS if s != "closed_book"]
        out["T2"][name] = {"n": len(qids), "spearman": round(spearman(ba, sa), 2),
                           "interval": [round(float(np.percentile(rhos, 2.5)), 2), round(float(np.percentile(rhos, 97.5)), 2)],
                           "spearman_no_closed_book": round(spearman([out["benchmark_acc"][s] for s in nc],
                                                                     [acc[s] for s in nc]), 2)}
        dec = {b + " vs " + a: decide(S, qids, a, b) for a, b in DECISIONS}
        agree = sum(dec[k][0] == bench_dec[k][0] for k in dec)
        opposite = sum({dec[k][0], bench_dec[k][0]} == {"adopt", "reject"} for k in dec)
        out["T3"][name] = {"decisions": dec, "agree": agree, "opposite": opposite, "of": len(dec)}

    # T5: router. Ridge regression on the question embedding, one model per structure, trained on the self-test.
    tr = sets["agenda+random"]
    by = {i["qid"]: i for i in items}
    Xs = answer.embed_queries([by[q]["question"] for q in tr])
    Xb = answer.embed_queries([B["dense"][q]["question"] for q in bq])
    Yb = np.array([[float(B[s][q]["judge"]) for s in ROUTE] for q in bq])
    Ys = np.array([[float(S[s][q]["judge"]) for s in ROUTE] for q in tr])
    calls = np.array([np.mean([B[s][q]["reader_usage"].get("calls", 1) for q in bq]) for s in ROUTE])

    def ridge_route(Xtr, Ytr, Xte, lam=1.0):
        mu = Ytr.mean(axis=0)
        W = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(len(Xtr)), Ytr - mu)
        return np.argmax(Xte @ Xtr.T @ W + mu, axis=1)

    pick = ridge_route(Xs, Ys, Xb)
    best = int(np.argmax(Yb.mean(axis=0)))
    routed = Yb[np.arange(len(bq)), pick]
    rng = np.random.default_rng(0)
    rand = [Yb[np.arange(len(bq)), rng.permutation(pick)].mean() for _ in range(2000)]
    # reference: the same router trained on half of the benchmark (with labels), tested on the other half
    half = rng.permutation(len(bq))
    a_, b_ = half[:len(bq) // 2], half[len(bq) // 2:]
    sup = ridge_route(Xb[a_], Yb[a_], Xb[b_])
    out["T5"] = {"structures": ROUTE, "benchmark_acc": [round(100 * v, 1) for v in Yb.mean(axis=0)],
                 "selftest_acc": [round(100 * v, 1) for v in Ys.mean(axis=0)],
                 "mix": [round(float(np.mean(pick == j)), 3) for j in range(len(ROUTE))],
                 "routed_acc": round(100 * float(routed.mean()), 1),
                 "routed_minus_best_single": boot(routed - Yb[:, best]),
                 "random_same_mix_acc": round(100 * float(np.mean(rand)), 1),
                 "oracle_acc": round(100 * float(Yb.max(axis=1).mean()), 1),
                 "routed_reader_calls": round(float(calls[pick].mean()), 2),
                 "best_single_reader_calls": round(float(calls[best]), 2),
                 "router_with_benchmark_labels_minus_best_single_on_held_out_half":
                     boot(Yb[b_, sup] - Yb[b_, int(np.argmax(Yb[a_].mean(axis=0)))])}
    json.dump(out, open(os.path.join(run_dir, "selftest_eval.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
