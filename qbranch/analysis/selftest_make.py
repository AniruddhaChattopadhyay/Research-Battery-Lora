"""Make the label-free self-test (notes/2026-12-20-views-and-planner-plan.md, section 2).

One item is a two-hop question from a path of the system's own graph: (x, r1, e) and (e, r2, o) from two
different passages. A writer model writes the question, and the reader with the two source passages must
give the answer o (the filter). No task label is used.

Sets: "agenda" (zero-knowledge graph; the passage of the first fact raised an open question about e),
"random" (zero-knowledge graph, all other paths), "other" (graph of plain triples).

Usage: uv run python analysis/selftest_make.py musique
Output: runs/<dataset>_nall/selftest.json and selftest_log.json
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import answer  # noqa: E402
import build  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402
import llm  # noqa: E402
from graph import Graph  # noqa: E402

TARGET = {"agenda": 400, "random": 200, "other": 200}
OVER = 3  # candidates per planned item

WRITER = """You write one test question from two facts of a knowledge graph.

Fact 1: ({x} | {r1} | {e})   source: passage A
Fact 2: ({e} | {r2} | {o})   source: passage B

Passage A:
{pa}

Passage B:
{pb}

Write one natural question that a user can ask. The rules:
1. The question names "{x}".
2. The question does not name "{e}" and does not name "{o}". It describes "{e}" through fact 1.
3. A reader needs the two facts to answer it.
4. The answer is "{o}", and it is the only correct answer.
Example: facts (Erik Hort | born_in | Montebello) and (Montebello | located_in | Rockland County) give "In which county is the birthplace of Erik Hort?".

Reject the pair when a passage does not support its fact, when the two facts are not about the same "{e}", when "{e}" or "{o}" is a general term (not one specific thing), or when the question has more than one correct answer.

Return JSON: {{"ok": true or false, "question": "...", "answer": "..."}}"""


def candidates(g, kind, rng):
    slots = {(s["pid"], s["s_norm"]) for s in g.open_slots}
    paths = answer.graph_paths(g)
    rng.shuffle(paths)
    seen, out = set(), []
    for a, b in paths:
        f1, f2 = g.facts[a], g.facts[b]
        has = (f1["pid"], f1["o_norm"]) in slots
        if (kind == "agenda") != has and kind != "other":
            continue
        if f1["o_norm"] in seen:
            continue
        seen.add(f1["o_norm"])
        out.append((f1, f2))
        if len(out) >= OVER * TARGET[kind]:
            break
    return out


def main(ds):
    run_dir = os.path.join(llm.ROOT, "runs", ds + "_nall")
    _, ps = data.load(ds, None)
    by_pid = {p["pid"]: p for p in ps}
    rng = random.Random(0)
    items, log = [], {}
    graphs = {"qbranch": Graph(build.load_records(os.path.join(run_dir, "build_qbranch")), "qbranch"),
              "openie": Graph(build.load_records(os.path.join(run_dir, "build_openie")), "openie")}
    for kind in ("agenda", "random", "other"):
        g = graphs["openie" if kind == "other" else "qbranch"]
        cands = candidates(g, kind, rng)

        def one(c):
            f1, f2 = c
            pa, pb = by_pid[f1["pid"]], by_pid[f2["pid"]]
            r = llm.chat(build.BUILD_MODEL, WRITER.format(x=f1["s"], r1=f1["r"], e=f1["o"], r2=f2["r"], o=f2["o"],
                                                          pa=answer.passage_text(pa), pb=answer.passage_text(pb)),
                         **build.BUILD_KW)
            j = llm.parse_json(r["text"])
            if not isinstance(j, dict) or not j.get("ok") or not str(j.get("question", "")).strip():
                return None, "writer_reject"
            q = str(j["question"]).strip()
            low = q.lower()
            if f1["o"].lower() in low or f2["o"].lower() in low:
                return None, "names_bridge_or_answer"
            pred, _ = answer.read(q, answer.fmt_passages([pa, pb]))
            if not evaluate.judge(q, f2["o"], pred):
                return None, "gold_reader_wrong"
            return {"question": q, "answer": f2["o"], "aliases": [f2["o"]], "gold_pids": [pa["pid"], pb["pid"]],
                    "set": kind, "bridge": f1["o"], "facts": [[f1["s"], f1["r"], f1["o"]], [f2["s"], f2["r"], f2["o"]]],
                    "fids": [f1["fid"], f2["fid"]], "batches": [f1["batch"], f2["batch"]]}, "ok"

        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(one, cands))
        counts = {}
        for _, why in res:
            counts[why] = counts.get(why, 0) + 1
        good = [it for it, _ in res if it][:TARGET[kind]]  # the first valid items, in the order of the candidates
        for i, it in enumerate(good):
            it["qid"] = "st_%s_%04d" % (kind, i)
        items += good
        log[kind] = {"candidates": len(cands), "kept": len(good), **counts}
        print(kind, log[kind], flush=True)
    json.dump(items, open(os.path.join(run_dir, "selftest.json"), "w"), indent=1)
    json.dump({"log": log, "usage": llm.usage_report()}, open(os.path.join(run_dir, "selftest_log.json"), "w"), indent=1)
    print(json.dumps(llm.usage_report()["total_cost_usd"]))


if __name__ == "__main__":
    main(sys.argv[1])
