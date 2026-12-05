"""E6 - New contributions: resumable escalation, conformal tail guarantees,
and an anatomy of the IVF certification gap.

Part A  Prefix-monotonicity of HNSW layer-0 search, validated on real data:
        (A1) the reference Python loop reproduces FAISS; (A2) resuming from
        ef0 to ef1 gives exactly the fresh-ef1 result and cost; (A3) per-query
        recall is monotone in ef on the full FAISS trace.
Part B  Restart vs resume escalation: the E4 policy sweep in both modes.
Part C  Conformal (Mondrian) budget selection: guaranteed P(recall >= r*) >= 1-a
        at lower mean cost than the non-adaptive conformal ef.
Part D  Certification gap: bisector vs Lagrangian-dual vs data-aware bounds vs
        the minimal (oracle) probe count, on SIFT and across dimension; plus the
        exact distance-to-cell limit, and the correlation with relative contrast.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import spearmanr

from _common import Out, load, log
from e4_adaptive import COMBINED, _dataset, part_b
from vectorproof.adaptive import CertifiedIVF, LogisticRisk, build_trace, subset
from vectorproof.adaptive.conformal import MondrianBudget, conformal_quantile, monotonicity_violations, required_budget
from vectorproof.adaptive.resumable_hnsw import HNSWGraph
from vectorproof.datasets import gaussian
from vectorproof.exact import exact_knn
from vectorproof.indexes import make_index
from vectorproof.metrics import recall_per_query, relative_contrast
from vectorproof.utils import cached_ground_truth, set_threads


# ------------------------------------------------------------------ Part A
def part_a(ix, ds, gt, cfg, label):
    g = HNSWGraph(ix)
    n = cfg["n_queries"]
    Q = ds.queries[:n]
    rows = []
    for ef in cfg["check_ef"]:
        r = ix.search(Q, 10, per_query=True, ef_search=ef)
        ids, nd = [], []
        for t in range(n):
            s = g.start(Q[t]).run(max(ef, 10))
            ids.append(s.topk(10)[1])
            nd.append(s.ndis)
        ids = np.array(ids)
        rows.append({"dataset": label, "check": "loop_vs_faiss", "ef0": ef, "ef1": ef,
                     "frac_identical_ids": float(np.mean((ids == r.ids).all(1))),
                     "mean_abs_ndis_diff": float(np.mean(np.abs(np.array(nd) - 1 - r.ndis))),
                     "recall_loop": float(recall_per_query(ids, gt[:n]).mean()),
                     "recall_faiss": float(recall_per_query(r.ids, gt[:n]).mean())})
        log(f"  A1 ef={ef}: {rows[-1]}")
    for ef0, ef1 in cfg["pairs"]:
        same_ids = same_cost = 0
        t_res = t_fresh = 0.0
        saved = []
        for t in range(n):
            t0 = time.perf_counter()
            a = g.start(Q[t]).run(ef0)
            c0 = a.ndis
            a.run(ef1)
            t_res += time.perf_counter() - t0
            t0 = time.perf_counter()
            b = g.start(Q[t]).run(ef1)
            t_fresh += time.perf_counter() - t0
            same_ids += np.array_equal(a.topk(10)[1], b.topk(10)[1])
            same_cost += a.ndis == b.ndis
            saved.append(c0 / b.ndis)
        rows.append({"dataset": label, "check": "resume_vs_fresh", "ef0": ef0, "ef1": ef1,
                     "frac_identical_ids": same_ids / n, "frac_identical_cost": same_cost / n,
                     "restart_overhead_avoided": float(np.mean(saved)),
                     "python_s_resume": t_res, "python_s_fresh": t_fresh})
        log(f"  A2 {ef0}->{ef1}: {rows[-1]}")
    return rows


# ------------------------------------------------------------------ Part C
def part_c(tr, k, cfg, label, n_base, seed=0):
    """Queries whose bin has no finite conformal budget fall back to exact search
    (recall 1, cost n_base + the wasted stage-0 work), which preserves the guarantee."""
    rows = []
    grid = sorted(tr)
    rec = {e: s.recall for e, s in tr.items()}
    nq = len(rec[grid[0]])
    rng = np.random.default_rng(seed)
    for split in range(cfg["n_splits"]):
        perm = rng.permutation(nq)
        a, b = int(nq * cfg["frac_train"]), int(nq * (cfg["frac_train"] + cfg["frac_cal"]))
        itr, ica, ite = perm[:a], perm[a:b], perm[b:]
        for target in cfg["targets"]:
            need = required_budget(rec, target)
            for alpha in cfg["alphas"]:
                # non-adaptive conformal: one ef for everybody
                q = conformal_quantile(need[ica], alpha)
                base = {"dataset": label, "split": split, "target": target, "alpha": alpha}
                if np.isfinite(q):
                    ef = int(q)
                    cov = np.mean(rec[ef][ite] >= target - 1e-12)
                    nd = float(tr[ef].ndis[ite].mean())
                    unb_fixed = 0.0
                else:  # no grid ef suffices for the quantile: exact search for everybody
                    ef, cov, nd, unb_fixed = np.nan, 1.0, float(n_base), 1.0
                rows.append({**base, "policy": "conformal-fixed", "ef0": np.nan, "bins": 1, "coverage": cov,
                             "mean_ndis": nd, "mean_ndis_restart": nd, "frac_unbounded": unb_fixed,
                             "mean_final_ef": ef})
                for ef0 in cfg["ef0"]:
                    st = tr[ef0]
                    X = np.c_[tuple(st.signals[n] for n in COMBINED)]
                    scores = {"risk-logistic": LogisticRisk().fit(X[itr], (st.recall[itr] < target).astype(float)).score(X)}
                    # budget regression: least squares of log(required ef) on standardised signals
                    y = np.log(np.minimum(need, 2 * grid[-1]))
                    mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-12
                    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
                    w = np.linalg.lstsq(Z[itr], y[itr], rcond=None)[0]
                    scores["budget-regression"] = Z @ w
                    for (sname, score), nb in [(sc, nb) for sc in scores.items() for nb in cfg["bins"]]:
                        m = MondrianBudget(nb, alpha, grid).set_edges(score[itr]).calibrate(score[ica], need[ica])
                        ef_q = m.predict(score[ite], ef0)
                        unb = ~np.isfinite(ef_q)
                        ef_use = np.where(unb, grid[-1], ef_q).astype(int)
                        R = np.stack([rec[e][ite] for e in grid], 1)
                        Nd = np.stack([tr[e].ndis[ite] for e in grid], 1)
                        col = np.searchsorted(grid, ef_use)
                        r_fin = np.where(unb, 1.0, R[np.arange(len(ite)), col])
                        nd_res = Nd[np.arange(len(ite)), col]  # resumable: cost of final ef
                        nd_rst = np.where(ef_use > ef0, tr[ef0].ndis[ite] + nd_res, nd_res)  # restart
                        # exact fallback for unbounded bins: stage-0 work + full scan
                        nd_res = np.where(unb, tr[ef0].ndis[ite] + n_base, nd_res)
                        nd_rst = np.where(unb, tr[ef0].ndis[ite] + n_base, nd_rst)
                        rows.append({**base, "policy": "conformal-mondrian", "score": sname, "ef0": ef0, "bins": nb,
                                     "coverage": float(np.mean(r_fin >= target - 1e-12)),
                                     "mean_ndis": float(nd_res.mean()), "mean_ndis_restart": float(nd_rst.mean()),
                                     "frac_unbounded": float(unb.mean()), "mean_final_ef": float(ef_use.mean()),
                                     "min_bin_count": int(m.bin_counts.min())})
    return rows


# ------------------------------------------------------------------ Part D
def _cert_rows(ds, gt, ivf, Q, label, bounds, extra=None, growth=1.25):
    rows = []
    C = ivf.centroids.astype(np.float64)
    Qp = Q.astype(np.float64)
    dqc = (Qp**2).sum(1)[:, None] - 2 * Qp @ C.T + (C**2).sum(1)[None, :]
    q_ord = np.argsort(dqc, axis=1, kind="stable")
    rank = np.argsort(q_ord, axis=1)
    _, lab = ivf._index.quantizer.search(np.ascontiguousarray(ds.base[gt.ravel()], np.float32), 1)
    need = np.take_along_axis(rank, lab.reshape(gt.shape), axis=1).max(1) + 1
    sizes = ivf.list_sizes()
    cum = np.cumsum(sizes[q_ord], axis=1)
    nd_or = cum[np.arange(len(Q)), need - 1] + ivf.nlist
    base = {"dataset": label, **(extra or {})}
    rows.append({**base, "bound": "oracle", "mean_nprobe": float(need.mean()), "median_nprobe": float(np.median(need)),
                 "frac_cells": float(need.mean() / ivf.nlist), "mean_ndis": float(nd_or.mean()),
                 "certified_frac": np.nan, "violations": 0})
    per_q = {"oracle": need}
    for b, na in bounds:
        t0 = time.perf_counter()
        c = CertifiedIVF(ivf, n_anchor=na, bound=b).search(Q, 10, growth=growth)
        dt = time.perf_counter() - t0
        rec = recall_per_query(c.ids, gt)
        rows.append({**base, "bound": f"{b}(A={na})", "mean_nprobe": float(c.nprobe_used.mean()),
                     "median_nprobe": float(np.median(c.nprobe_used)), "frac_cells": float(c.nprobe_used.mean() / ivf.nlist),
                     "mean_ndis": float(c.ndis.mean()), "certified_frac": float(c.certified.mean()),
                     "violations": int((rec[c.certified] < 1).sum()), "ms_per_query": dt / len(Q) * 1e3})
        per_q[b] = c.nprobe_used
    return rows, per_q


def part_d(cfg):
    rows, corr = [], []
    s = cfg.get("sift")
    if s is None:
        return rows, corr, []
    lab = s.get("label", "sift1m")
    ds = load(s["dataset"])
    D100, I100 = cached_ground_truth(ds.base, ds.queries, 100)
    ivf = make_index("faiss-ivfflat", ds.d, **s["ivf"])
    ivf.build(ds.base)
    Q, gt = ds.queries[: s["n_queries"]], I100[: s["n_queries"], :10]
    set_threads(1)
    r, per_q = _cert_rows(ds, gt, ivf, Q, lab, [tuple(b) for b in s["bounds"]])
    rows += r
    rc = relative_contrast(ds.base, Q, D100[: s["n_queries"]])
    for name, v in per_q.items():
        rho, p = spearmanr(rc, v)
        corr.append({"dataset": lab, "bound": name, "spearman_rc_vs_nprobe": rho, "p_value": p})
    log(f"  D sift: " + " | ".join(f"{x['bound']}: {x['mean_nprobe']:.0f} cells" for x in r))
    set_threads(12)
    g = cfg.get("dims") or {"dims": []}
    for d in g["dims"]:
        dsg = gaussian(g["n"], d, g["n_queries"], seed=0)
        _, Ig = cached_ground_truth(dsg.base, dsg.queries, 100)
        ivf = make_index("faiss-ivfflat", d, **g["ivf"])
        ivf.build(dsg.base)
        set_threads(1)
        r, _ = _cert_rows(dsg, Ig[:, :10], ivf, dsg.queries, f"gaussian-d{d}", [tuple(b) for b in g["bounds"]], {"d": d})
        rows += r
        set_threads(12)
        log(f"  D d={d}: " + " | ".join(f"{x['bound']}: {x['frac_cells']:.2f}" for x in r))
    # exact distance-to-cell limit (dual with all centroids as anchors, many iterations)
    lim = []
    e = cfg.get("exact_cell") or {"dims": []}
    for d in e["dims"]:
        dsg = gaussian(e["n"], d, e["n_queries"], seed=1)
        Dd, Ig = exact_knn(dsg.base, dsg.queries, 10)
        ivf = make_index("faiss-ivfflat", d, nlist=e["nlist"])
        ivf.build(dsg.base)
        _, lab = ivf._index.quantizer.search(dsg.base, 1)
        cx = CertifiedIVF(ivf, n_anchor=e["nlist"] - 1, bound="dual", dual_iters=e["iters"])
        cb = CertifiedIVF(ivf, n_anchor=8)
        cdat = CertifiedIVF(ivf, bound="data")
        for i in range(e["n_queries"]):
            q = dsg.queries[i].astype(np.float64)
            dq = ((cx.C - q) ** 2).sum(1)
            order = np.argsort(dq)
            rk = np.sqrt(Dd[i, -1])
            dist = np.sqrt(((dsg.base - dsg.queries[i]) ** 2).sum(1))
            pmin = np.full(e["nlist"], np.inf)
            np.minimum.at(pmin, lab[:, 0], dist)
            lim.append({"d": d, "query": i, "r_k": rk,
                        "cells_with_a_neighbour": int(np.sum(pmin <= rk)),
                        "open_bisector": int(np.sum(cb.lower_bounds(q, dq, order) < rk)),
                        "open_data_box": int(np.sum(cdat.data_lower_bounds(q, dq, order) < rk)),
                        "open_exact_cell": int(np.sum(cx.dual_lower_bounds(q, dq, order) < rk)),
                        "median_cell_dist_over_rk": float(np.median(cx.dual_lower_bounds(q, dq, order)) / rk),
                        "median_nearest_point_in_cell_over_rk": float(np.median(pmin[np.isfinite(pmin)]) / rk)})
        log(f"  exact-cell d={d}: open(exact)={np.mean([x['open_exact_cell'] for x in lim if x['d'] == d]):.0f} "
            f"needed={np.mean([x['cells_with_a_neighbour'] for x in lim if x['d'] == d]):.1f}")
    return rows, corr, lim


def run(cfg):
    out = Out("e6_novel", cfg)
    k = 10
    A, B, Cc = [], [], []
    for dcfg in cfg["datasets"]:
        set_threads(12)
        ds = _dataset(dcfg["data"])
        label = dcfg["label"]
        _, I100 = cached_ground_truth(ds.base, ds.queries, 100, ds.metric)
        ix = make_index("faiss-hnsw", ds.d, ds.metric, **dcfg["hnsw"])
        log(f"[{label}] build HNSW")
        ix.build(ds.base)
        set_threads(1)
        if "resume_check" in dcfg:
            A += part_a(ix, ds, I100[:, :k], dcfg["resume_check"], label)
        log(f"[{label}] trace")
        tr = build_trace(ix, ds.queries, I100[:, :k], k, cfg["ef_grid"], ds.metric)
        viol = monotonicity_violations({e: s.recall for e, s in tr.items()})
        A.append({"dataset": label, "check": "recall_monotone_in_ef", "frac_queries_violating": viol})
        log(f"[{label}] monotonicity violations: {viol}")
        for resume in (False, True):
            B += part_b(tr, k, cfg["policies"], label, cfg.get("n_splits", 5), cfg.get("seed", 0), resume=resume)
        Cc += part_c(tr, k, cfg["conformal"], label, ds.n, cfg.get("seed", 0))
        log(f"[{label}] policies + conformal done")
        set_threads(12)
        del ix
    out.csv(A, "prefix_monotonicity.csv")
    out.csv(B, "policies_restart_vs_resume.csv.gz")
    out.csv(Cc, "conformal.csv")
    rows, corr, lim = part_d(cfg["certificate"])
    out.csv(rows, "certification_gap.csv")
    out.csv(corr, "certificate_vs_contrast.csv")
    out.csv(lim, "exact_cell_limit.csv")
    out.finish()
