"""E4 - Query-adaptive search under a matched computational budget.

Part A  (failure detection) Can a query tell, from its own search output, that
        it is likely to have low recall?  AUROC of each observable signal for
        the event "recall@10 < target" at a base budget ef0, compared with
        ground-truth hardness measures (LID, relative contrast) as references.
Part B  (two-stage escalation) Search at ef0; if the risk score exceeds a
        threshold calibrated on a disjoint calibration split, re-search at ef1.
        Compared with fixed-ef search at the same mean number of distance
        computations, and against two controls: random escalation (same rate)
        and an oracle that escalates the truly worst queries (upper bound).
Part C  (stability doubling) Double ef until two consecutive top-k lists agree.
Part D  (certified IVF) Probe IVF cells until the bisector certificate proves
        the top-k exact (alpha = 1) or a relaxed stopping rule fires (alpha < 1).
Part E  online re-execution of one policy, to validate trace-based evaluation.
"""

from __future__ import annotations

import itertools

import numpy as np

from _common import Out, ground_truth, load, log
from vectorproof.adaptive import (
    CertifiedIVF,
    auroc,
    build_trace,
    fit_combined,
    fixed,
    instability,
    matched_fixed,
    single_search_signals,
    stability_doubling,
    subset,
    threshold_for_rate,
    two_stage,
)
from vectorproof.datasets import gaussian
from vectorproof.exact import normalize_rows
from vectorproof.indexes import make_index
from vectorproof.metrics import lid_mle, paired_bootstrap_diff, recall_per_query, relative_contrast, summarize
from vectorproof.utils import cached_ground_truth, set_threads

COMBINED = ("contrast", "lid_hat", "boundary", "short_walk")
METRICS = ("mean_recall", "p5_recall", "p1_recall", "frac_lt_0.8")


def _dataset(cfg):
    if cfg["kind"] == "gaussian":
        return gaussian(cfg["n"], cfg["d"], cfg["n_queries"], seed=cfg.get("seed", 0))
    return load(cfg)


def _fixed_curve(trace, idx=None):
    t = trace if idx is None else subset(trace, idx)
    return [(fixed(t, ef).summary()["mean_ndis"], fixed(t, ef).summary()) for ef in sorted(t)]


def part_a(trace, H, k, ef0s, targets, label):
    rows = []
    for ef0, target in itertools.product(ef0s, targets):
        s = trace[ef0]
        bad = s.recall < target
        sig = dict(s.signals)
        if 2 * ef0 in trace:
            sig["instability(ef0,2ef0)"] = instability(s.ids, trace[2 * ef0].ids, k)
        for name, v in {**sig, **{f"GT:{h}": x for h, x in H.items()}}.items():
            ok = np.isfinite(v)
            rows.append({"dataset": label, "ef0": ef0, "target": target, "signal": name,
                         "base_rate": float(bad.mean()), "auroc": auroc(v[ok], bad[ok])})
    return rows


def part_b(trace, k, cfg, label, n_splits, seed, resume=False):
    rows = []
    nq = len(trace[min(trace)].recall)
    rng = np.random.default_rng(seed)
    for split in range(n_splits):
        perm = rng.permutation(nq)
        cal, test = perm[: nq // 2], perm[nq // 2 :]
        tc, tt = subset(trace, cal), subset(trace, test)
        curve = _fixed_curve(tt)
        for ef0 in cfg["ef0"]:
            for mult in cfg["ef1_mult"]:
                ef1 = ef0 * mult
                if ef1 not in trace or ef0 not in trace:
                    continue
                sc, st = tc[ef0], tt[ef0]
                model = fit_combined(sc, sc.recall < cfg["combined_target"], COMBINED)
                scores_c = {n: sc.signals[n] for n in COMBINED}
                scores_t = {n: st.signals[n] for n in COMBINED}
                scores_c["combined"] = model.score(np.c_[tuple(sc.signals[n] for n in COMBINED)])
                scores_t["combined"] = model.score(np.c_[tuple(st.signals[n] for n in COMBINED)])
                # oracle: escalate where the true gain from escalation is largest
                scores_t["oracle"] = tt[ef1].recall - st.recall + 1e-6 * (1 - st.recall)
                scores_c["oracle"] = tc[ef1].recall - sc.recall + 1e-6 * (1 - sc.recall)
                for rate in cfg["rates"]:
                    for name in list(scores_t) + ["random"]:
                        if name == "random":
                            esc = np.random.default_rng(seed + split).random(len(test)) < rate
                        else:
                            thr = threshold_for_rate(scores_c[name], rate)
                            esc = scores_t[name] > thr
                        o = two_stage(tt, ef0, ef1, esc, resume=resume)
                        s = o.summary()
                        row = {"dataset": label, "split": split, "mode": "resume" if resume else "restart", "policy": "two-stage", "signal": name,
                               "ef0": ef0, "ef1": ef1, "rate_target": rate, **s}
                        for m in METRICS:
                            mf = matched_fixed(curve, s["mean_ndis"], m)
                            row[f"fixed_{m}_interp"] = mf["interp"]
                            row[f"fixed_{m}_conservative"] = mf["conservative"]
                        rows.append(row)
        # stability doubling
        for ef0, tau, efmax in itertools.product(cfg["stab_ef0"], cfg["stab_tau"], cfg["stab_efmax"]):
            try:
                o = stability_doubling(tt, ef0, efmax, k, tau, resume=resume)
            except KeyError:
                continue
            s = o.summary()
            row = {"dataset": label, "split": split, "mode": "resume" if resume else "restart", "policy": "stability-doubling", "signal": f"tau={tau}",
                   "ef0": ef0, "ef1": efmax, "rate_target": np.nan, **s}
            for m in METRICS:
                mf = matched_fixed(curve, s["mean_ndis"], m)
                row[f"fixed_{m}_interp"] = mf["interp"]
                row[f"fixed_{m}_conservative"] = mf["conservative"]
            rows.append(row)
        for ef in sorted(tt):
            rows.append({"dataset": label, "split": split, "mode": "resume" if resume else "restart", "policy": "fixed", "signal": "-", "ef0": ef,
                         "ef1": ef, "rate_target": 0.0, **fixed(tt, ef).summary()})
    return rows


def paired_check(trace, k, cfg, label, seed):
    """Paired bootstrap CI for (adaptive - fixed) on p5 and mean recall, on one
    split, for the configured headline policy vs the cheapest fixed ef whose
    cost is at least the adaptive cost (conservative comparison)."""
    nq = len(trace[min(trace)].recall)
    perm = np.random.default_rng(seed).permutation(nq)
    cal, test = perm[: nq // 2], perm[nq // 2 :]
    tc, tt = subset(trace, cal), subset(trace, test)
    h = cfg["headline"]
    ef0, ef1 = h["ef0"], h["ef0"] * h["ef1_mult"]
    sc, st = tc[ef0], tt[ef0]
    model = fit_combined(sc, sc.recall < cfg["combined_target"], COMBINED)
    s_c = model.score(np.c_[tuple(sc.signals[n] for n in COMBINED)])
    s_t = model.score(np.c_[tuple(st.signals[n] for n in COMBINED)])
    esc = s_t > threshold_for_rate(s_c, h["rate"])
    o = two_stage(tt, ef0, ef1, esc)
    cost = o.ndis.mean()
    efs = sorted(tt)
    costs = [tt[e].ndis.mean() for e in efs]
    ge = [e for e, c in zip(efs, costs) if c >= cost]
    ef_fix = ge[0]
    f = tt[ef_fix]
    p5 = lambda v: np.quantile(v, 0.05, method="lower")  # noqa: E731
    fail = lambda v: np.mean(v < 0.8)  # noqa: E731
    out = {"dataset": label, "ef0": ef0, "ef1": ef1, "rate": h["rate"], "adaptive_mean_ndis": cost,
           "fixed_ef": ef_fix, "fixed_mean_ndis": float(f.ndis.mean())}
    for name, st_ in (("mean", np.mean), ("p5", p5), ("frac_lt_0.8", fail)):
        d, lo, hi = paired_bootstrap_diff(o.recall, f.recall, stat=st_, n_boot=1000, seed=seed)
        out[f"diff_{name}"], out[f"diff_{name}_lo"], out[f"diff_{name}_hi"] = d, lo, hi
    return out, (ef0, ef1, model, h["rate"], s_c)


def part_e(index, queries, gt, trace, k, ef0, ef1, model, rate, s_cal, test_idx):
    """Online execution of the headline policy; must equal its trace evaluation."""
    Q = queries[test_idx]
    r0 = index.search(Q, max(k, ef0), per_query=True, ef_search=ef0)
    sig = single_search_signals(r0.distances, k)
    sig["short_walk"] = -np.log(np.maximum(r0.ndis, 1.0))
    score = model.score(np.c_[tuple(sig[n] for n in COMBINED)])
    esc = score > threshold_for_rate(s_cal, rate)
    ids = r0.ids[:, :k].copy()
    nd = r0.ndis.copy()
    if esc.any():
        r1 = index.search(Q[esc], k, per_query=True, ef_search=ef1)
        ids[esc] = r1.ids
        nd[esc] += r1.ndis
    rec = recall_per_query(ids, gt[test_idx, :k])
    tr = two_stage(subset(trace, test_idx), ef0, ef1, esc)
    return {"online_mean_recall": float(rec.mean()), "trace_mean_recall": float(tr.recall.mean()),
            "online_mean_ndis": float(nd.mean()), "trace_mean_ndis": float(tr.ndis.mean()),
            "identical_recall_vectors": bool(np.array_equal(rec, tr.recall)),
            "identical_cost_vectors": bool(np.allclose(nd, tr.ndis))}


def part_d(ds, D100, I100, spec, label, nq):
    rows = []
    ivf = make_index("faiss-ivfflat", ds.d, ds.metric, **spec["params"])
    ivf.build(ds.base)
    Q, gt = ds.queries[:nq], I100[:nq, :10]
    set_threads(1)
    for p in spec["fixed_nprobe"]:
        if p > ivf.nlist:
            continue
        r = ivf.search(Q, 10, per_query=True, nprobe=p)
        rec = recall_per_query(r.ids, gt)
        rows.append({"dataset": label, "policy": "fixed-nprobe", "param": p, **summarize(rec, "r10_"),
                     "mean_ndis": float(r.ndis.mean()), "p99_ndis": float(np.percentile(r.ndis, 99)),
                     "mean_ms": float(r.seconds.mean() * 1e3), "certified_frac": np.nan, "mean_nprobe": p})
    # oracle: the smallest nprobe that makes each query's top-k exact (needs GT)
    prep = normalize_rows if ds.metric == "cosine" else (lambda a: np.ascontiguousarray(a, np.float32))
    C = ivf.centroids.astype(np.float64)
    Qp = prep(Q).astype(np.float64)
    dqc = (Qp**2).sum(1)[:, None] - 2 * Qp @ C.T + (C**2).sum(1)[None, :]
    q_ord = np.argsort(dqc, axis=1, kind="stable")
    rank = np.argsort(q_ord, axis=1)  # rank[i, cell] = position of cell in query i's probe order
    _, lab = ivf._index.quantizer.search(prep(ds.base[gt.ravel()]), 1)  # cell of each true neighbour
    lab = lab.reshape(gt.shape)
    need = np.take_along_axis(rank, lab, axis=1).max(1) + 1
    sizes = ivf.list_sizes()
    cum = np.cumsum(sizes[q_ord], axis=1)
    nd_or = cum[np.arange(len(Q)), need - 1] + ivf.nlist
    rows.append({"dataset": label, "policy": "oracle-nprobe", "param": np.nan, **summarize(np.ones(len(Q)), "r10_"),
                 "mean_ndis": float(nd_or.mean()), "p99_ndis": float(np.percentile(nd_or, 99)),
                 "mean_ms": np.nan, "certified_frac": np.nan, "mean_nprobe": float(need.mean()),
                 "median_nprobe": float(np.median(need)), "p99_nprobe": float(np.percentile(need, 99))})
    log(f"  oracle nprobe: mean={need.mean():.1f} median={np.median(need):.0f} p99={np.percentile(need, 99):.0f}")
    cert = CertifiedIVF(ivf, n_anchor=spec.get("n_anchor", 8))
    for a in spec["alphas"]:
        c = cert.search(Q, 10, nprobe_start=spec.get("nprobe_start", 1), alpha=a, growth=spec.get("growth", 2.0))
        rec = recall_per_query(c.ids, gt)
        viol = int((rec[c.certified] < 1.0).sum())
        rows.append({"dataset": label, "policy": "certified-ivf", "param": a, **summarize(rec, "r10_"),
                     "mean_ndis": float(c.ndis.mean()), "p99_ndis": float(np.percentile(c.ndis, 99)),
                     "mean_ms": float(c.seconds.mean() * 1e3), "certified_frac": float(c.certified.mean()),
                     "mean_nprobe": float(c.nprobe_used.mean()), "certificate_violations": viol})
        log(f"  cert alpha={a}: recall={rec.mean():.4f} p5={np.quantile(rec, .05):.2f} "
            f"certified={c.certified.mean():.3f} nprobe={c.nprobe_used.mean():.1f} viol={viol}")
    set_threads(12)
    return rows


def run(cfg):
    out = Out("e4_adaptive", cfg)
    k = cfg.get("k", 10)
    A, B, D, extras = [], [], [], []
    for dcfg in cfg["datasets"]:
        set_threads(12)
        ds = _dataset(dcfg["data"])
        label = dcfg["label"]
        D100, I100 = cached_ground_truth(ds.base, ds.queries, 100, ds.metric)
        H = {"lid": lid_mle(D100, 100), "rc_inv": 1.0 / relative_contrast(ds.base, ds.queries, D100)}
        if "hnsw" in dcfg:
            ix = make_index("faiss-hnsw", ds.d, ds.metric, **dcfg["hnsw"])
            log(f"[{label}] build HNSW {dcfg['hnsw']}")
            ix.build(ds.base)
            set_threads(1)
            log(f"[{label}] trace over ef grid {cfg['ef_grid']}")
            tr = build_trace(ix, ds.queries, I100[:, :k], k, cfg["ef_grid"], ds.metric)
            out.npz(f"trace_{label}.npz", **{f"{ef}_{a}": getattr(s, a) for ef, s in tr.items()
                                             for a in ("recall", "ndis", "seconds")})
            A += part_a(tr, H, k, cfg["detect_ef0"], cfg["detect_targets"], label)
            log(f"[{label}] policy sweep")
            B += part_b(tr, k, cfg["policies"], label, cfg.get("n_splits", 5), cfg.get("seed", 0))
            pc, (ef0, ef1, model, rate, s_cal) = paired_check(tr, k, cfg["policies"], label, cfg.get("seed", 0))
            perm = np.random.default_rng(cfg.get("seed", 0)).permutation(len(ds.queries))
            pc.update(part_e(ix, ds.queries, I100, tr, k, ef0, ef1, model, rate, s_cal, perm[len(perm) // 2 :]))
            extras.append(pc)
            log(f"[{label}] headline: {pc}")
            set_threads(12)
            del ix
        if "ivf" in dcfg:
            log(f"[{label}] certified IVF")
            D += part_d(ds, D100, I100, dcfg["ivf"], label, dcfg["ivf"].get("n_queries", 2000))
    out.csv(A, "detection_auroc.csv")
    out.csv(B, "policies.csv.gz")
    out.csv(D, "certified_ivf.csv")
    out.csv(extras, "headline_paired.csv")
    # certificate vs dimension (synthetic)
    cd = cfg.get("certificate_vs_dim")
    if cd:
        rows = []
        for d in cd["dims"]:
            ds = gaussian(cd["n"], d, cd["n_queries"], seed=0)
            D100, I100 = cached_ground_truth(ds.base, ds.queries, 100)
            rows += [dict(r, d=d) for r in part_d(ds, D100, I100, cd["ivf"], f"gaussian-d{d}", cd["n_queries"])]
        out.csv(rows, "certificate_vs_dim.csv")
    out.finish()
