"""Run the online build for one dataset slice and one variant.

Example: uv run python src/run_build.py --dataset hotpotqa --n 100 --variant qbranch --batches 5
Output: runs/<dataset>_n<n>/build_<variant>/batch_XX.jsonl and usage.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import data  # noqa: E402
import llm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="hotpotqa")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--variant", choices=["qbranch", "qbranch_noopen", "openie", "qbranch_qa", "qbranch_events", "qbranch_hist",
                                      "qbranch_hist_qa", "qbranch_hist_f", "qbranch_hist_q"],
                default="qbranch")
ap.add_argument("--k_examples", type=int, default=8, help="qbranch_qa: pool pairs per passage")
ap.add_argument("--batches", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_batches", type=int, default=0, help="stop after this number of batches (smoke test)")
ap.add_argument("--out_tag", default="", help="suffix of the build directory")
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--model", default=build.BUILD_MODEL, help="build model (ablation of the model size)")
ap.add_argument("--reasoning", default="off", choices=["off", "default"],
                help="default: do not send the reasoning option (for models that cannot disable it)")
a = ap.parse_args()
if a.model != build.BUILD_MODEL and not a.out_tag:  # a build directory holds the records of one model only
    sys.exit("--model needs --out_tag")

qs, ps = data.load(a.dataset, a.n or None)
run_dir = os.path.join(llm.ROOT, "runs", "%s_n%s" % (a.dataset, a.n or "all"))
out_dir = os.path.join(run_dir, "build_" + a.variant + a.out_tag)
print("%s: %d questions, %d passages, %d batches -> %s" % (a.dataset, len(qs), len(ps), a.batches, out_dir))
examples_fn = None
if a.variant in build.QA:
    pool, eval_ids = data.faq_pool(a.dataset, qs)
    os.makedirs(out_dir, exist_ok=True)
    pool_path = os.path.join(run_dir, "faq_pool.json")
    if not os.path.exists(pool_path):  # the pool is deterministic; keep the file of the first build
        json.dump({"pool": pool, "eval_qids": eval_ids, "k": a.k_examples}, open(pool_path, "w"), indent=1,
                  default=list)
    print("example pool: %d questions, k = %d per passage, evaluate on %d questions" % (len(pool), a.k_examples,
                                                                                         len(eval_ids)))
    examples_fn = lambda pid: data.faq_examples(pool, pid, a.k_examples)  # noqa: E731
batches = data.stream_batches(ps, a.batches, a.seed)
kw = dict(build.BUILD_KW)
if a.reasoning == "default":
    kw.pop("reasoning")
build.build(batches[:a.max_batches] if a.max_batches else batches, a.variant, out_dir, model=a.model,
            workers=a.workers, examples_fn=examples_fn, kw=kw)
recs = build.load_records(out_dir)
cost = sum((r.get("usage") or {}).get("cost", 0) for r in recs)
rep = {**llm.usage_report(), "build_cost_from_records_usd": round(cost, 4), "model": a.model}
json.dump(rep, open(os.path.join(out_dir, "usage.json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
