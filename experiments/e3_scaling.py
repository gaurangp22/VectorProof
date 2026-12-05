"""E3 - Dimensionality, data distribution and dataset size.

Part A: synthetic uniform / Gaussian / clustered data, n fixed, d swept; fixed
index and search parameters. Also one sparse high-dimensional (cosine) point.
Part B: SIFT subsets of increasing size with fixed HNSW parameters and IVF with
nlist = sqrt(n).
"""

from __future__ import annotations

import numpy as np

from _common import Out, load, log
from vectorproof.datasets import clustered, gaussian, sparse, uniform
from vectorproof.indexes import make_index
from vectorproof.metrics import lid_mle, recall_per_query, relative_contrast, summarize
from vectorproof.utils import cached_ground_truth, set_threads

GENS = {"uniform": uniform, "gaussian": gaussian, "clustered": clustered}


def _eval(ds, D100, I100, specs, extra):
    rows = []
    lid = lid_mle(D100, 100)
    rc = relative_contrast(ds.base, ds.queries, D100)
    for spec in specs:
        kind = spec["kind"]
        p = dict(spec.get("params", {}))
        if "nlist" in p and p["nlist"] == "sqrt":
            p["nlist"] = int(round(np.sqrt(ds.n)))
        ix = make_index(kind, ds.d, ds.metric, **p)
        bt = ix.build(ds.base)
        bkey = "ef_search" if "hnsw" in kind else "nprobe"
        for b in spec["budgets"]:
            r = ix.search(ds.queries, 10, **{bkey: b})
            rec = recall_per_query(r.ids, I100[:, :10])
            rows.append({
                **extra, "index": kind, "params": str(p), "budget": b, "build_s": bt,
                "lid_median": float(np.nanmedian(lid)), "rc_median": float(np.median(rc[np.isfinite(rc)])),
                "ndis_mean": float(r.ndis.mean()), "ndis_frac_of_n": float(r.ndis.mean() / ds.n),
                **summarize(rec, "r10_"),
            })
    return rows


def run(cfg):
    out = Out("e3_scaling", cfg)
    set_threads(cfg.get("threads", 12))
    A = cfg["dimension"]
    rows = []
    for gen in A["generators"]:
        for d in A["dims"]:
            for seed in A["seeds"]:
                kw = {"n_clusters": A.get("n_clusters", 64)} if gen == "clustered" else {}
                ds = GENS[gen](A["n"], d, A["n_queries"], seed=seed, **kw)
                D100, I100 = cached_ground_truth(ds.base, ds.queries, 100)
                rows += _eval(ds, D100, I100, A["indexes"], {"generator": gen, "d": d, "n": A["n"], "seed": seed})
                log(f"{gen} d={d} seed={seed}: " + ", ".join(f"{r['index']}@{r['budget']}={r['r10_mean']:.3f}" for r in rows[-4:]))
    sp = A.get("sparse")
    if sp:
        ds = sparse(A["n"], sp["d"], A["n_queries"], density=sp["density"], seed=0)
        D100, I100 = cached_ground_truth(ds.base, ds.queries, 100, "cosine")
        rows += _eval(ds, D100, I100, A["indexes"], {"generator": f"sparse-p{sp['density']}", "d": sp["d"], "n": A["n"], "seed": 0})
        log("sparse: " + ", ".join(f"{r['index']}@{r['budget']}={r['r10_mean']:.3f}" for r in rows[-4:]))
    out.csv(rows, "dimension.csv")

    B = cfg["size"]
    full = load(B["dataset"])
    rows = []
    for n in B["sizes"]:
        base = full.base[:n]
        q = full.queries[: B["n_queries"]]
        from vectorproof.datasets import Dataset

        ds = Dataset(f"sift-{n}", base, q)
        D100, I100 = cached_ground_truth(base, q, 100)
        rows += _eval(ds, D100, I100, B["indexes"], {"n": n})
        log(f"size n={n}: " + ", ".join(f"{r['index']}@{r['budget']}={r['r10_mean']:.3f}" for r in rows[-4:]))
    out.csv(rows, "size.csv")
    out.finish()
