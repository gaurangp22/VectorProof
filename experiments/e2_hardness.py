"""E2 - Which queries fail? Hardness measures and out-of-distribution queries.

Part A (SIFT-1M, in-distribution): relate per-query recall at fixed budgets to
ground-truth hardness measures (LID, relative contrast, expansion).
Part B (query distribution shift): compare recall distributions of
in-distribution queries with synthetic out-of-distribution query sets, on
SIFT-1M and on a clustered synthetic dataset.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from _common import Out, ground_truth, load, log
from vectorproof.datasets import clustered
from vectorproof.exact import exact_knn
from vectorproof.indexes import make_index
from vectorproof.metrics import expansion, lid_mle, recall_per_query, relative_contrast, summarize
from vectorproof.utils import cached_ground_truth, set_threads


def _hardness(base, queries, d100, seed=0):
    return {
        "lid": lid_mle(d100, 100),
        "rc": relative_contrast(base, queries, d100, sample=2000, seed=seed),
        "expansion": expansion(d100, 10),
    }


def _sift_ood(ds, n, seed):
    rng = np.random.default_rng(seed)
    mu = ds.base.mean(0)
    cov = np.cov(ds.base[rng.choice(ds.n, min(ds.n, 100_000), replace=False)].T)
    gauss = rng.multivariate_normal(mu, cov, n).astype(np.float32)
    lo, hi = ds.base.min(0), ds.base.max(0)
    unif = (lo + rng.random((n, ds.d)) * (hi - lo)).astype(np.float32)
    # in-distribution queries perturbed by isotropic noise whose norm is twice the
    # median nearest-neighbour distance of the clean queries (a "near" shift)
    q = ds.queries[:n]
    from vectorproof.exact import exact_knn

    d1, _ = exact_knn(ds.base, q[:200], 1)
    scale = 2.0 * float(np.median(np.sqrt(d1[:, 0])))
    noise = rng.standard_normal((n, ds.d))
    noise *= scale / np.linalg.norm(noise, axis=1, keepdims=True)
    noisy = (q + noise).astype(np.float32)
    return {"noisy-2xNN": noisy, "gaussian-moment-matched": gauss, "uniform-box": unif}


def run(cfg):
    out = Out("e2_hardness", cfg)
    set_threads(cfg.get("threads", 12))
    ds = load(cfg["dataset"])
    D100, I100 = ground_truth(ds, 100)
    H = _hardness(ds.base, ds.queries, D100)
    rows, corr_rows, dec_rows, ood_rows = [], [], [], []
    per = {}
    for spec in cfg["indexes"]:
        ix = make_index(spec["kind"], ds.d, ds.metric, **spec.get("params", {}))
        log(f"build {spec['kind']} {spec.get('params')}")
        ix.build(ds.base)
        bkey = "ef_search" if "hnsw" in spec["kind"] else "nprobe"
        for b in spec["budgets"]:
            tag = f"{spec['kind']}|{spec.get('params')}|{bkey}={b}"
            rec = recall_per_query(ix.search(ds.queries, 10, **{bkey: b}).ids, I100[:, :10])
            per[tag] = rec
            for h, v in H.items():
                ok = np.isfinite(v)
                rho, pval = spearmanr(v[ok], rec[ok])
                corr_rows.append({"config": tag, "hardness": h, "spearman_rho": rho, "p_value": pval})
            # recall by LID decile
            dec = np.digitize(H["lid"], np.nanquantile(H["lid"], np.linspace(0.1, 0.9, 9)))
            fails = rec < 0.8
            for q in range(10):
                m = dec == q
                dec_rows.append({
                    "config": tag, "lid_decile": q + 1, "lid_median": float(np.nanmedian(H["lid"][m])),
                    "recall_mean": float(rec[m].mean()), "recall_p5": float(np.quantile(rec[m], 0.05, method="lower")),
                    "frac_lt_0.8": float(fails[m].mean()),
                    "share_of_all_failures": float(fails[m].sum() / max(fails.sum(), 1)),
                })
            rows.append({"config": tag, **summarize(rec, "r10_")})
            log(f"  {tag}: mean={rec.mean():.4f} rho(LID)={corr_rows[-3]['spearman_rho']:.3f}")
        # ---- OOD queries on the same index
        nq = cfg.get("ood_queries", 2000)
        sets = {"in-distribution": ds.queries[:nq], **_sift_ood(ds, nq, 0)}
        for name, Q in sets.items():
            d, i = (D100[:nq], I100[:nq]) if name == "in-distribution" else cached_ground_truth(ds.base, Q, 100)
            lid = lid_mle(d, 100)
            for b in spec["budgets"]:
                rec = recall_per_query(ix.search(Q, 10, **{bkey: b}).ids, i[:, :10])
                ood_rows.append({
                    "dataset": cfg.get("label", "sift-1m"), "index": spec["kind"], "budget": b, "query_set": name,
                    "lid_median": float(np.nanmedian(lid)), "nn_dist_median": float(np.median(np.sqrt(d[:, 0]))),
                    **summarize(rec, "r10_"),
                })
                per[f"ood|sift|{spec['kind']}|{b}|{name}"] = rec
        del ix
    # ---- synthetic clustered OOD study
    sc = cfg.get("synthetic")
    for mode in (("in", "between", "uniform", "far") if sc else ()):
        sds = clustered(sc["n"], sc["d"], sc["n_queries"], n_clusters=sc["n_clusters"], seed=sc["seed"], query_mode=mode)
        d, i = cached_ground_truth(sds.base, sds.queries, 100)
        lid = lid_mle(d, 100)
        for spec in sc["indexes"]:
            ix = make_index(spec["kind"], sds.d, **spec.get("params", {}))
            ix.build(sds.base)
            bkey = "ef_search" if "hnsw" in spec["kind"] else "nprobe"
            for b in spec["budgets"]:
                r = ix.search(sds.queries, 10, **{bkey: b})
                rec = recall_per_query(r.ids, i[:, :10])
                ood_rows.append({
                    "dataset": f"clustered-d{sc['d']}", "index": spec["kind"], "budget": b, "query_set": mode,
                    "lid_median": float(np.nanmedian(lid)), "nn_dist_median": float(np.median(np.sqrt(d[:, 0]))),
                    "ndis_mean": float(r.ndis.mean()), **summarize(rec, "r10_"),
                })
                per[f"ood|clustered|{spec['kind']}|{b}|{mode}"] = rec
            log(f"  clustered/{mode} {spec['kind']}: {[round(x['r10_mean'], 3) for x in ood_rows[-len(spec['budgets']):]]}")
    out.csv(rows, "summary.csv")
    out.csv(corr_rows, "correlations.csv")
    out.csv(dec_rows, "lid_deciles.csv")
    out.csv(ood_rows, "ood.csv")
    out.npz("per_query.npz", **{k: v.astype(np.float32) for k, v in per.items()},
            **{f"hardness_{k}": v for k, v in H.items()})
    out.finish()
