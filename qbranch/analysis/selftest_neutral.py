"""A self-test that does not use a graph (exploratory, added after the first results of 2026-12-20).

The first self-test takes its items from the facts of one build, and it prefers the structures of that build.
This set takes its items from the passages only. A path is a passage A whose text names the title of a
passage B (B is the bridge). The writer model writes a two-hop question about the title of A whose answer
is in B. The filter is the same: the reader with A and B must give the answer.

Usage: uv run python analysis/selftest_neutral.py musique
Output: runs/<dataset>_nall/selftest_neutral.json
"""
import collections
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import answer  # noqa: E402
import build  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402
import llm  # noqa: E402

TARGET, OVER = 400, 3

WRITER = """You write one two-hop test question from two passages.

Passage A (title: {ta}):
{pa}

Passage B (title: {tb}):
{pb}

Passage A names "{tb}". Write one natural question that a user can ask. The rules:
1. The question names "{ta}".
2. The question does not name "{tb}". It describes "{tb}" through its relation to "{ta}" in passage A.
3. The answer is one short, specific fact about "{tb}" that only passage B gives.
4. The question has only one correct answer.
Example: A says that Erik Hort was born in Montebello, and B says that Montebello is in Rockland County. Question: "In which county is the birthplace of Erik Hort?" Answer: "Rockland County".

Reject the pair when "{tb}" in passage A is not the subject of passage B, or when no question can follow the rules.

Return JSON: {{"ok": true or false, "question": "...", "answer": "..."}}"""


def main(ds):
    run_dir = os.path.join(llm.ROOT, "runs", ds + "_nall")
    _, ps = data.load(ds, None)
    count = collections.Counter(p["title"] for p in ps)
    by_title = {p["title"]: p for p in ps if count[p["title"]] == 1 and len(p["title"]) >= 5}
    rng = random.Random(0)
    order = list(ps)
    rng.shuffle(order)
    word = re.compile(r"[A-Z][\w'.-]*(?: (?:of |the |de |and )?[A-Z][\w'.-]*){0,4}")
    seen, cands = set(), []
    for pa in order:
        hits = [m for m in set(word.findall(pa["text"])) if m in by_title and m != pa["title"] and m not in seen
                and m.lower() not in pa["title"].lower() and pa["title"].lower() not in m.lower()]
        if not hits:
            continue
        tb = rng.choice(sorted(hits))
        seen.add(tb)
        cands.append((pa, by_title[tb]))
        if len(cands) >= OVER * TARGET:
            break

    def one(c):
        pa, pb = c
        r = llm.chat(build.BUILD_MODEL, WRITER.format(ta=pa["title"], tb=pb["title"], pa=pa["text"], pb=pb["text"]),
                     **build.BUILD_KW)
        j = llm.parse_json(r["text"])
        if not isinstance(j, dict) or not j.get("ok") or not str(j.get("question", "")).strip() \
                or not str(j.get("answer", "")).strip():
            return None, "writer_reject"
        q, ans = str(j["question"]).strip(), str(j["answer"]).strip()
        if pb["title"].lower() in q.lower() or ans.lower() in q.lower():
            return None, "names_bridge_or_answer"
        pred, _ = answer.read(q, answer.fmt_passages([pa, pb]))
        if not evaluate.judge(q, ans, pred):
            return None, "gold_reader_wrong"
        return {"question": q, "answer": ans, "aliases": [ans], "gold_pids": [pa["pid"], pb["pid"]],
                "set": "neutral", "bridge": pb["title"]}, "ok"

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, cands))
    counts = collections.Counter(why for _, why in res)
    good = [it for it, _ in res if it][:TARGET]
    for i, it in enumerate(good):
        it["qid"] = "st_neutral_%04d" % i
    json.dump(good, open(os.path.join(run_dir, "selftest_neutral.json"), "w"), indent=1)
    print({"candidates": len(cands), "kept": len(good), **counts}, llm.usage_report()["total_cost_usd"])


if __name__ == "__main__":
    main(sys.argv[1])
