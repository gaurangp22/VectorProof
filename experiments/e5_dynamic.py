"""E5 - Reliability under dynamic workloads.

Part A  growth: SIFT-1M inserted in chunks. HNSW (native incremental insert),
        IVF-Flat with centroids frozen after training on the first chunk, and
        IVF-Flat explicitly *rebuilt* (re-trained) at each step.
Part B  distribution drift: a Gaussian mixture whose centres move between
        phases. IVF trained on phase 0 then fed later phases (native insert) vs
        an explicit rebuild; HNSW with incremental insertion. Evaluated with
        current-phase queries.
Part C  deletion churn: repeated delete-10% / insert-10% cycles on backends
        with native deletion (usearch HNSW, IVF-Flat), against an explicit
        rebuild of the same live set. FAISS HNSW cannot delete and is
        reported as such (rebuild-only).
"""

from __future__ import annotations

import time

import numpy as np

from _common import Out, load, log
from vectorproof.datasets import drifting_mixture
from vectorproof.exact import ExactSearch
from vectorproof.indexes import make_index
from vectorproof.metrics import recall_per_query, summarize
from vectorproof.utils import set_threads
from vectorproof.workloads import self_reachability


def _gt(x, ids, q, k=10, metric="l2"):
    _, pos = ExactSearch(x, metric=metric).search(q, k)
    return ids[pos]


def _eval(ix, q, gt, sp, k=10):
    r = ix.search(q, k, **sp)
    return {**summarize(recall_per_query(r.ids, gt, k), "r10_"), "mean_ndis": float(r.ndis.mean())}


def _imbalance(ivf):
    s = ivf.list_sizes().astype(float)
    return {"list_cv": float(s.std() / max(s.mean(), 1e-9)), "list_max_over_mean": float(s.max() / max(s.mean(), 1e-9)),
            "frac_empty_lists": float(np.mean(s == 0))}


def part_a(cfg):
    ds = load(cfg["dataset"])
    q = ds.queries[: cfg["n_queries"]]
    chunks = np.array_split(np.arange(ds.n), cfg["n_chunks"])
    hnsw = make_index("faiss-hnsw", ds.d, **cfg["hnsw"])
    hnsw.build(np.empty((0, ds.d), np.float32))
    frozen = make_index("faiss-ivfflat", ds.d, **cfg["ivf"])
    rows = []
    t_h = 0.0
    for step, c in enumerate(chunks):
        x = ds.base[c]
        t0 = time.perf_counter()
        hnsw.add(x, c.astype(np.int64))
        t_h += time.perf_counter() - t0
        if step == 0:
            frozen.build(x, c.astype(np.int64))
        else:
            frozen.add(x, c.astype(np.int64))
        live = np.concatenate(chunks[: step + 1])
        gt = _gt(ds.base[live], live, q)
        n = len(live)
        for ef in cfg["ef"]:
            rows.append({"part": "growth", "n": n, "index": "faiss-hnsw (incremental)", "budget": ef,
                         "cum_insert_s": t_h, **_eval(hnsw, q, gt, {"ef_search": ef})})
        for p in cfg["nprobe"]:
            rows.append({"part": "growth", "n": n, "index": "ivf-flat (frozen centroids)", "budget": p,
                         **_imbalance(frozen), **_eval(frozen, q, gt, {"nprobe": p})})
        rb = make_index("faiss-ivfflat", ds.d, **cfg["ivf"])
        t0 = time.perf_counter()
        rb.build(ds.base[live], live.astype(np.int64))
        tr = time.perf_counter() - t0
        for p in cfg["nprobe"]:
            rows.append({"part": "growth", "n": n, "index": "ivf-flat (rebuilt each step)", "budget": p,
                         "rebuild_s": tr, **_imbalance(rb), **_eval(rb, q, gt, {"nprobe": p})})
        log(f"growth n={n}: " + " | ".join(f"{r['index'][:14]}@{r['budget']}={r['r10_mean']:.3f}" for r in rows[-6:]))
    return rows


def part_b(cfg):
    rows = []
    for shift in cfg["shifts"]:
        for seed in cfg["seeds"]:
            phases = drifting_mixture(cfg["n_phases"], cfg["n_per_phase"], cfg["d"], cfg["n_queries"],
                                      n_clusters=cfg["n_clusters"], shift=shift, seed=seed)
            ivf = make_index("faiss-ivfflat", cfg["d"], **cfg["ivf"], seed=seed)
            hnsw = make_index("faiss-hnsw", cfg["d"], **cfg["hnsw"])
            hnsw.build(np.empty((0, cfg["d"]), np.float32))
            xs, ids = [], []
            for t, ph in enumerate(phases):
                pid = np.arange(t * cfg["n_per_phase"], (t + 1) * cfg["n_per_phase"], dtype=np.int64)
                if t == 0:
                    ivf.build(ph.base, pid)
                else:
                    ivf.add(ph.base, pid)
                hnsw.add(ph.base, pid)
                xs.append(ph.base)
                ids.append(pid)
                X, I = np.concatenate(xs), np.concatenate(ids)
                gt = _gt(X, I, ph.queries)
                rb = make_index("faiss-ivfflat", cfg["d"], **cfg["ivf"], seed=seed)
                rb.build(X, I)
                common = {"part": "drift", "shift": shift, "seed": seed, "phase": t, "n": len(X)}
                for p in cfg["nprobe"]:
                    rows.append({**common, "index": "ivf-flat (trained on phase 0)", "budget": p,
                                 **_imbalance(ivf), **_eval(ivf, ph.queries, gt, {"nprobe": p})})
                    rows.append({**common, "index": "ivf-flat (rebuilt)", "budget": p,
                                 **_imbalance(rb), **_eval(rb, ph.queries, gt, {"nprobe": p})})
                for ef in cfg["ef"]:
                    rows.append({**common, "index": "faiss-hnsw (incremental)", "budget": ef,
                                 **_eval(hnsw, ph.queries, gt, {"ef_search": ef})})
            log(f"drift shift={shift} seed={seed}: final " +
                " | ".join(f"{r['index'][:18]}@{r['budget']}={r['r10_mean']:.3f}" for r in rows[-5:]))
    return rows


def part_c(cfg):
    ds = load(cfg["dataset"])
    n0, nchg = cfg["n_live"], int(cfg["n_live"] * cfg["churn_frac"])
    q = ds.queries[: cfg["n_queries"]]
    rows = []
    for kind, bp, sps in (("usearch-hnsw", cfg["hnsw"], [{"ef_search": e} for e in cfg["ef"]]),
                          ("faiss-ivfflat", cfg["ivf"], [{"nprobe": p} for p in cfg["nprobe"]])):
        for seed in cfg["seeds"]:
            rng = np.random.default_rng(seed)
            order = rng.permutation(ds.n)
            live = order[:n0].copy()
            pool = list(order[n0:])
            ix = make_index(kind, ds.d, **bp)
            ix.build(ds.base[live], live.astype(np.int64))
            t_del = t_ins = 0.0
            for cyc in range(cfg["cycles"] + 1):
                if cyc > 0:
                    gone = rng.choice(live, nchg, replace=False)
                    new = np.array(pool[:nchg], dtype=np.int64)
                    del pool[:nchg]
                    t0 = time.perf_counter()
                    ix.remove(gone.astype(np.int64))
                    t_del += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    ix.add(ds.base[new], new)
                    t_ins += time.perf_counter() - t0
                    live = np.concatenate([np.setdiff1d(live, gone), new])
                if cyc % cfg["eval_every"] and cyc != cfg["cycles"]:
                    continue
                gt = _gt(ds.base[live], live, q)
                rb = make_index(kind, ds.d, **bp)
                t0 = time.perf_counter()
                rb.build(ds.base[live], live.astype(np.int64))
                t_rb = time.perf_counter() - t0
                for sp in sps:
                    b = list(sp.values())[0]
                    common = {"part": "churn", "backend": kind, "seed": seed, "cycle": cyc,
                              "replaced_frac": cyc * cfg["churn_frac"], "n_live": len(live), "budget": b}
                    reach = self_reachability(ix, ds.base[live], live, sample=cfg["reach_sample"], seed=seed, **sp)
                    reach_rb = self_reachability(rb, ds.base[live], live, sample=cfg["reach_sample"], seed=seed, **sp)
                    rows.append({**common, "variant": "native updates", **_eval(ix, q, gt, sp),
                                 "self_reach": reach, "memory_mib": ix.memory_bytes() / 2**20,
                                 "ntotal": ix.ntotal, "cum_delete_s": t_del, "cum_insert_s": t_ins})
                    rows.append({**common, "variant": "explicit rebuild", **_eval(rb, q, gt, sp),
                                 "self_reach": reach_rb, "memory_mib": rb.memory_bytes() / 2**20,
                                 "ntotal": rb.ntotal, "rebuild_s": t_rb})
                log(f"churn {kind} seed={seed} cycle={cyc}: " +
                    " | ".join(f"{r['variant'][:6]}@{r['budget']}={r['r10_mean']:.4f}/reach={r['self_reach']:.4f}" for r in rows[-2 * len(sps):]))
    rows.append({"part": "churn", "backend": "faiss-hnsw", "variant": "unsupported: no native delete (rebuild only)"})
    return rows


def run(cfg):
    out = Out("e5_dynamic", cfg)
    set_threads(cfg.get("threads", 12))
    if "growth" in cfg:
        out.csv(part_a(cfg["growth"]), "growth.csv")
    if "drift" in cfg:
        out.csv(part_b(cfg["drift"]), "drift.csv")
    if "churn" in cfg:
        out.csv(part_c(cfg["churn"]), "churn.csv")
    out.finish()
