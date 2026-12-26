"""Relation views (figure panel d): a view is the set of facts of one group of relations.

The groups come from k-means on the embeddings of the relation names. No task label is used.
"""
import collections

import numpy as np

import answer


def relation_views(graph, k=12, seed=0, iters=50):
    """Return (view_of, groups). view_of[fid] is the view id of a fact. groups[v] is the list of
    (relation, number of facts) of view v, most frequent first."""
    count = collections.Counter(f["r"] for f in graph.facts)
    rels = sorted(count)
    m = answer.embed_queries([r.replace("_", " ") for r in rels])
    w = np.array([count[r] for r in rels], dtype=np.float32)
    rng = np.random.default_rng(seed)
    c = m[rng.choice(len(rels), k, replace=False, p=w / w.sum())]
    for _ in range(iters):
        lab = np.argmax(m @ c.T, axis=1)
        for j in range(k):
            sel = lab == j
            if sel.any():
                v = (m[sel] * w[sel, None]).sum(0)
                c[j] = v / max(np.linalg.norm(v), 1e-9)
    lab = np.argmax(m @ c.T, axis=1)
    rel_view = {r: int(v) for r, v in zip(rels, lab)}
    groups = [sorted(((r, count[r]) for r in rels if rel_view[r] == j), key=lambda x: -x[1]) for j in range(k)]
    return [rel_view[f["r"]] for f in graph.facts], groups
