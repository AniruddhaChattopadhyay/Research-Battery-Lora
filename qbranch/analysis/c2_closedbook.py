"""How much of an answered open question does the build model know without any passage?

The streams (news of 2023, Wikipedia) are in the training data of the build model. For each C2 row with an
answered predicted question or an answered strict control question, the build model answers the question
with no evidence (closed book). The judge compares its answer with the answer that the checker took from the
later fact. A high share means that the later documents are not new to the model (the stream is
in-distribution).

With all answered rows (--n 100000), the output also splits the gap (predicted - strict control) into answers
that the model knows closed-book and answers that it does not know (bootstrap over entities).

Usage: uv run python analysis/c2_closedbook.py <c2 file> [--n 300] [--min_batch 1] [--model <build model>] [--tag all]
Output: <c2 file without .json>_closedbook[_<tag>].json
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import build  # noqa: E402
import evaluate  # noqa: E402
import llm  # noqa: E402
import prompts  # noqa: E402
from graph import norm_entity  # noqa: E402


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


path = sys.argv[1]
N = int(arg("--n", 300))
MIN_BATCH = int(arg("--min_batch", 0))
MODEL = arg("--model", build.BUILD_MODEL)
d = json.load(open(path))
TAG = arg("--tag", "")
items, base = [], []
for ri, r in enumerate(d["rows"]):
    if not r.get("q_fit") or r["batch"] < MIN_BATCH:
        continue
    ent = norm_entity(r["slot"][0])
    base.append((ri, r.get("s_norm") or ent))
    for key, q in (("pred", r["q"]), ("random_fit", r["q_fit"])):
        c = r.get(key)
        if not (c and c["answered"] and c.get("answer")):
            continue
        f = c.get("fact")
        if norm_entity(c["answer"]) == ent or (f and norm_entity(f[0]) == norm_entity(f[2])):
            continue  # the rule against name-only answers
        items.append({"row": ri, "kind": key, "question": q, "answer": c["answer"], "fact": f, "batch": r["batch"]})
rng = random.Random(0)
sample = []
for kind in ("pred", "random_fit"):
    part = [x for x in items if x["kind"] == kind]
    sample += rng.sample(part, min(N, len(part)))


def one(x):
    r = llm.chat(MODEL, prompts.CLOSED_BOOK.format(question=x["question"]), max_tokens=400,
                 reasoning={"enabled": False})
    text = r["text"]
    pred = text.rsplit("Answer:", 1)[-1].strip() if "Answer:" in text else text.strip()[-200:]
    return {**x, "closed_book": pred, "known": evaluate.judge(x["question"], x["answer"], pred)}


with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(one, sample))
out = {"file": path, "model": MODEL, "min_batch": MIN_BATCH}
for kind in ("pred", "random_fit"):
    v = np.array([float(x["known"]) for x in rows if x["kind"] == kind])
    bs = np.random.default_rng(0)
    b = [v[bs.integers(0, len(v), len(v))].mean() for _ in range(5000)]
    out[kind] = {"n": len(v), "known_closed_book": [round(float(v.mean()), 4), round(float(np.percentile(b, 2.5)), 4),
                                                    round(float(np.percentile(b, 97.5)), 4)]}
if len(sample) == len(items):  # all answered rows: split the gap by "known closed-book"
    val = {(x["row"], x["kind"]): x["known"] for x in rows}
    ents = sorted({e for _, e in base})
    idx = {e: i for i, e in enumerate(ents)}
    n = np.zeros(len(ents))
    s = {k: np.zeros(len(ents)) for k in ("gap", "gap_known", "gap_not_known", "pred_not_known", "ctrl_not_known")}
    for ri, e in base:
        i = idx[e]
        n[i] += 1
        for kind, sign in (("pred", 1.0), ("random_fit", -1.0)):
            if (ri, kind) in val:
                kn = val[(ri, kind)]
                s["gap"][i] += sign
                s["gap_known" if kn else "gap_not_known"][i] += sign
                if not kn:
                    s["pred_not_known" if kind == "pred" else "ctrl_not_known"][i] += 1
    w = np.random.default_rng(0).multinomial(len(ents), np.ones(len(ents)) / len(ents), size=5000).astype(float)
    out["rows"], out["entities"] = int(n.sum()), len(ents)
    for k, v in s.items():
        b = (w @ v) / np.maximum(w @ n, 1)
        out[k] = [round(float(v.sum() / n.sum()), 4), round(float(np.percentile(b, 2.5)), 4),
                  round(float(np.percentile(b, 97.5)), 4)]
out["cost_usd"] = llm.usage_report()["total_cost_usd"]
print(json.dumps(out, indent=1))
json.dump({**out, "answers": rows}, open(path[:-5] + "_closedbook%s.json" % ("_" + TAG if TAG else ""), "w"), indent=1)
