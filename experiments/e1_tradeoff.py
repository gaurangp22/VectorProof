"""E1 - Accuracy / efficiency trade-off, per-query recall distributions, memory.

For each index specification and each search budget we measure, on the full
query set:
  * per-query recall@1, recall@10 (id-based and tie-aware) and recall@100;
  * throughput (batched, all threads);
and on a latency subset, one query at a time with one thread:
  * p50 / p95 / p99 latency and distance computations per query.
Index construction is repeated over seeds where configured (HNSW: random
insertion order; IVF: k-means seed) to expose construction variance.
"""

from __future__ import annotations

import time

import numpy as np

from _common import Out, ground_truth, load, log
from vectorproof.indexes import make_index
from vectorproof.metrics import bootstrap_ci, latency_summary, quantile_ci, recall_per_query, summarize, tie_aware_recall
from vectorproof.utils import set_threads


def _budget_key(kind):
    return "ef_search" if "hnsw" in kind else ("nprobe" if "ivf" in kind else None)


def run(cfg):
    out = Out("e1_tradeoff", cfg)
    ds = load(cfg["dataset"])
    k = cfg.get("k", 10)
    D100, I100 = ground_truth(ds, 100)
    gt10 = I100[:, :k]
    nlat = cfg.get("latency_queries", 2000)
    lat_q = ds.queries[:nlat]
    rows, perq = [], {}
    threads = cfg.get("threads", 0) or None
    for spec in cfg["indexes"]:
        kind = spec["kind"]
        params = spec.get("params", {})
        budgets = spec.get("budgets", [None])
        for seed in spec.get("seeds", [0]):
            set_threads(threads or 12)
            p = dict(params)
            x, ids = ds.base, None
            if "ivf" in kind:
                p["seed"] = seed
            elif "hnsw" in kind and seed != 0:
                perm = np.random.default_rng(seed).permutation(ds.n)
                x, ids = ds.base[perm], perm.astype(np.int64)
            ix = make_index(kind, ds.d, ds.metric, **p)
            log(f"build {kind} {params} seed={seed}")
            bt = ix.build(x, ids)
            mem = ix.memory_bytes()
            log(f"  built in {bt:.1f}s, {mem / 2**20:.1f} MiB")
            bkey = _budget_key(kind)
            for b in budgets:
                sp = {bkey: b} if bkey else {}
                set_threads(threads or 12)
                t0 = time.perf_counter()
                r = ix.search(ds.queries, k, **sp)
                qps = len(ds.queries) / (time.perf_counter() - t0)
                rec = recall_per_query(r.ids, gt10, k)
                rec_tie = tie_aware_recall(ds.base, ds.queries, r.ids, D100[:, :k], k, ds.metric)
                rec1 = tie_aware_recall(ds.base, ds.queries, r.ids[:, :1], D100[:, :1], 1, ds.metric)
                r100 = ix.search(ds.queries, 100, **sp)
                rec100 = recall_per_query(r100.ids, I100, 100)
                set_threads(1)
                nl = nlat if kind != "faiss-flat" else min(nlat, 200)
                rl = ix.search(lat_q[:nl], k, per_query=True, **sp)
                m, lo, hi = bootstrap_ci(rec, seed=seed)
                p5, p5lo, p5hi = quantile_ci(rec, 0.05)
                row = {
                    "index": kind, "params": str(params), "seed": seed, "budget_param": bkey, "budget": b,
                    "build_s": bt, "memory_mib": mem / 2**20, "bytes_per_vector": mem / ds.n, "qps_batch": qps,
                    **summarize(rec, "r10_"), "r10_mean_ci_lo": lo, "r10_mean_ci_hi": hi,
                    "r10_p5_ci_lo": p5lo, "r10_p5_ci_hi": p5hi,
                    "r10tie_mean": float(rec_tie.mean()), "r10tie_p5": float(np.quantile(rec_tie, 0.05, method="lower")),
                    "r1_mean": float(rec1.mean()), "r100_mean": float(rec100.mean()),
                    "r100_p5": float(np.quantile(rec100, 0.05, method="lower")),
                    "ndis_mean": float(rl.ndis.mean()), "ndis_p99": float(np.percentile(rl.ndis, 99)),
                    **latency_summary(rl.seconds), "latency_queries": nl,
                }
                rows.append(row)
                perq[f"{kind}|{params}|s{seed}|{b}"] = rec.astype(np.float32)
                log(f"  {bkey}={b}: R@10 mean={row['r10_mean']:.4f} p5={row['r10_p5']:.2f} "
                    f"min={row['r10_min']:.1f} lat_p99={row['lat_ms_p99']:.2f}ms qps={qps:.0f}")
            del ix
    out.csv(rows, "summary.csv")
    out.npz("per_query_recall10.npz", **perq)
    out.finish()
