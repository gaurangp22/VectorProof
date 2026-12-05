"""E0 - Ground-truth validation.

Computes exact top-100 neighbours of the SIFT-1M queries with the NumPy engine
and cross-checks them against the reference neighbours shipped with the
ANN-Benchmarks file (computed by different software), and against FAISS
IndexFlatL2 on a query subset. Disagreements are classified as genuine errors
vs. distance ties.
"""

from __future__ import annotations

import time

import numpy as np

from _common import Out, load, log
from vectorproof.exact import distances_to_ids
from vectorproof.indexes import make_index
from vectorproof.utils import cached_ground_truth


def run(cfg):
    out = Out("e0_groundtruth", cfg)
    ds = load(cfg["dataset"])
    k = cfg.get("k", 100)
    log(f"exact search: n={ds.n} d={ds.d} q={len(ds.queries)} k={k}")
    t0 = time.perf_counter()
    D, I = cached_ground_truth(ds.base, ds.queries, k, ds.metric)
    t_gt = time.perf_counter() - t0
    ref = ds.meta.get("reference_neighbors")
    res = {"gt_seconds_or_cache": t_gt, "n": ds.n, "d": ds.d, "nq": len(ds.queries), "k": k}
    if ref is not None:
        ref = ref[:, :k]
        res["ref_exact_id_order_agreement"] = float(np.mean(I == ref))
        res["ref_set_agreement"] = float(np.mean([np.intersect1d(a, b).size / k for a, b in zip(I, ref)]))
        # classify disagreements: is each reference id *as close* as our k-th neighbour?
        dref = distances_to_ids(ds.base, ds.queries, ref, ds.metric)
        thr = D[:, -1:]
        mism = np.array([np.setdiff1d(b, a).size for a, b in zip(I, ref)])
        tie_ok = (dref <= thr * (1 + 1e-6) + 1e-9).all(1)
        res["queries_with_set_mismatch"] = int((mism > 0).sum())
        res["mismatching_queries_explained_by_ties"] = int(((mism > 0) & tie_ok).sum())
        res["max_rel_dist_error_vs_reference"] = float(np.nanmax(np.abs(np.sort(dref, 1) - D) / np.maximum(D, 1e-9)))
        # integer-valued SIFT has many exact distance ties at the k-th position
        res["frac_queries_with_tie_at_k"] = float(np.mean(np.isclose(D[:, k - 1], D[:, k - 2])))
    sub = cfg.get("faiss_check_queries", 1000)
    fl = make_index("faiss-flat", ds.d, ds.metric)
    fl.build(ds.base)
    r = fl.search(ds.queries[:sub], k)
    res["faiss_flat_set_agreement"] = float(
        np.mean([np.intersect1d(a, b).size / k for a, b in zip(I[:sub], r.ids)])
    )
    # timing of our engine on a fresh subset (no cache)
    from vectorproof.exact import ExactSearch

    t0 = time.perf_counter()
    ExactSearch(ds.base, metric=ds.metric).search(ds.queries[:200], k)
    res["numpy_exact_ms_per_query"] = (time.perf_counter() - t0) / 200 * 1e3
    t0 = time.perf_counter()
    fl.search(ds.queries[:200], k)
    res["faiss_flat_ms_per_query_batched"] = (time.perf_counter() - t0) / 200 * 1e3
    for kk, v in res.items():
        print(f"  {kk}: {v}")
    out.finish({"results": res})
    return res
