"""For a history build: the share of answered predicted rows whose answering passage had the question in its prompt.

A history build shows open questions of memory to later passages. A row counts as "in prompt" when a passage
with the title and the batch of the answering fact had the question of the row in its memory block.

Usage: uv run python analysis/c2_inprompt.py <c2 file of the build, own facts> [--min_batch 1]
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import build  # noqa: E402
from graph import norm_entity  # noqa: E402

path = sys.argv[1]
MIN_BATCH = int(sys.argv[sys.argv.index("--min_batch") + 1]) if "--min_batch" in sys.argv else 1
d = json.load(open(path))
recs = build.load_records(os.path.join(d["run_dir"], d.get("build_dir") or "build_" + d["variant"]))
shown = collections.defaultdict(set)  # (title, batch) -> open questions in the prompts of these passages
for rec in recs:
    for line in (rec.get("mem") or ["", ""])[1].split("\n"):
        if line.startswith("- "):
            shown[(rec["title"], rec["batch"])].add(line[2:].strip())
n = hit = 0
for r in d["rows"]:
    c = r.get("pred")
    if not (r.get("q_fit") and r["batch"] >= MIN_BATCH and c and c["answered"]):
        continue
    f = c.get("fact")
    if norm_entity(c.get("answer")) == norm_entity(r["slot"][0]) or (f and norm_entity(f[0]) == norm_entity(f[2])):
        continue
    n += 1
    hit += str(r["q"]).strip() in shown.get((c.get("fact_title"), c.get("fact_batch")), ())
print(json.dumps({"file": path, "answered_predicted_rows": n, "question_in_prompt_of_answering_passage": hit,
                  "share": round(hit / max(1, n), 4)}))
