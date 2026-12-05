"""E6b: exact budget matching for the restart-vs-resume policy comparison.

E4/E6 compare an adaptive policy with fixed-ef search at the *same mean cost*
by interpolating the fixed curve between grid points (log-cost, linear). The
fixed-ef curve is curved, so interpolation is biased by an unknown sign, and
the "conservative" alternative (cheapest grid ef with cost >= the policy's)
favours fixed search. The measured E6 gains on SIFT lie between those two
numbers, so this experiment removes the ambiguity: it measures the fixed curve
at *every integer ef* on the same index and the same test splits, so that the
nearest fixed points are one ef apart.

Outputs (results/e6b_dense_fixed/):
  dense_fixed_curve.csv   mean recall / failure rate / cost per integer ef (all queries)
  dense_matched.csv       every resume/restart two-stage row re-matched on the dense curve
"""

from __future__ import annotations

import numpy as np

from _common import Out, log
from e4_adaptive import _dataset, part_b
from vectorproof.adaptive import build_trace
from vectorproof.indexes import make_index
from vectorproof.metrics import recall_per_query, tie_aware_recall
from vectorproof.utils import cached_ground_truth, set_threads


def _dense(ix, queries, gt, k, efs):
    R = np.zeros((len(efs), len(queries)), np.float32)
    N = np.zeros((len(efs), len(queries)), np.float64)
    for i, ef in enumerate(efs):
        # same semantics as build_trace: return max(k, ef) results, keep the top k
        r = ix.search(queries, max(k, int(ef)), per_query=True, ef_search=int(ef))
        R[i] = recall_per_query(r.ids[:, :k], gt, k)
        N[i] = r.ndis
        if ef % 32 == 0:
            log(f"  dense ef={ef}: R@10={R[i].mean():.4f} ndis={N[i].mean():.1f}")
    return R, N


def _match(cost, c, m):
    """Linear interpolation in cost between adjacent integer-ef points, plus the
    cheapest point with cost >= the policy's cost (conservative)."""
    order = np.argsort(c)
    c, m = c[order], m[order]
    interp = float(np.interp(cost, c, m))
    ge = np.where(c >= cost)[0]
    return interp, (float(m[ge[0]]) if ge.size else np.nan)


def run(cfg):
    out = Out("e6b_dense_fixed", cfg)
    k = 10
    set_threads(12)
    ds = _dataset(cfg["data"])
    _, I100 = cached_ground_truth(ds.base, ds.queries, 100, ds.metric)
    gt = I100[:, :k]
    ix = make_index("faiss-hnsw", ds.d, ds.metric, **cfg["hnsw"])
    log("build HNSW")
    ix.build(ds.base)
    set_threads(1)
    log("trace on the E6 grid")
    tr = build_trace(ix, ds.queries, gt, k, cfg["ef_grid"], ds.metric)
    # Diagnose recall decreases along ef (the prefix proposition assumes distinct
    # distances; SIFT has integer coordinates and many exact ties).
    D100, _ = cached_ground_truth(ds.base, ds.queries, 100, ds.metric)
    grid = sorted(tr)
    Rg = np.stack([tr[e].recall for e in grid], 1)
    bad = np.where((np.diff(Rg, axis=1) < -1e-12).any(1))[0]
    diag = []
    for qi in bad:
      try:
        tie_k = bool(np.isclose(D100[qi, k - 1], D100[qi, k], rtol=1e-6))
        ta = [float(tie_aware_recall(ds.base, ds.queries[qi:qi + 1], tr[e].ids[qi:qi + 1, :k], D100[qi:qi + 1], k)[0])
              for e in grid]
        drops = [(grid[j], grid[j + 1]) for j in range(len(grid) - 1) if Rg[qi, j + 1] < Rg[qi, j] - 1e-12]
        diag.append({"query": int(qi), "tie_at_k": tie_k, "n_drops": len(drops), "drops": str(drops),
                     "tie_aware_monotone": bool(np.all(np.diff(ta) >= -1e-12)),
                     "id_recall_by_ef": str(Rg[qi].round(2).tolist()), "tie_recall_by_ef": str(np.round(ta, 2).tolist())})
      except Exception as e:  # diagnosis must never abort the run
        log(f"  diagnosis failed for query {qi}: {e!r}")
        diag.append({"query": int(qi), "tie_at_k": False, "tie_aware_monotone": False, "error": repr(e)})
    log(f"recall decreases: {len(bad)} queries; tie at rank k for {sum(d['tie_at_k'] for d in diag)}; "
        f"tie-aware recall monotone for {sum(d['tie_aware_monotone'] for d in diag)}")
    out.csv(diag, "monotonicity_diagnosis.csv")

    log(f"dense fixed curve, ef = {cfg['dense_min']}..{cfg['dense_max']}")
    efs = np.arange(cfg["dense_min"], cfg["dense_max"] + 1)
    R, N = _dense(ix, ds.queries, gt, k, efs)
    # sanity: the dense curve must agree with the trace at shared ef values (determinism)
    for ef in sorted(set(cfg["ef_grid"]) & set(efs.tolist())):
        i = int(ef - efs[0])
        nr = int(np.sum(R[i] != tr[ef].recall.astype(np.float32)))
        nn = int(np.sum(N[i] != tr[ef].ndis))
        if nr or nn:
            log(f"  WARNING ef={ef}: {nr} recall and {nn} cost mismatches vs trace")
    # diagnostic: does a k-search equal the top-k of a k_out=ef search? (ties at rank k can differ)
    D100, _ = cached_ground_truth(ds.base, ds.queries, 100, ds.metric)
    krows = []
    for ef in cfg.get("k_vs_ef_check", [16, 64, 128]):
        a = ix.search(ds.queries, k, per_query=True, ef_search=int(ef))
        b = ix.search(ds.queries, max(k, int(ef)), per_query=True, ef_search=int(ef))
        diff = ~np.all(np.sort(a.ids, 1) == np.sort(b.ids[:, :k], 1), 1)
        ra, rb = recall_per_query(a.ids, gt, k), recall_per_query(b.ids[:, :k], gt, k)
        # a tie at the k-th returned distance explains a set difference
        tie = np.isclose(b.distances[:, k - 1], b.distances[:, k], rtol=1e-6) if b.distances.shape[1] > k else np.zeros(len(diff), bool)
        krows.append({"ef": ef, "n_set_differs": int(diff.sum()), "n_recall_differs": int(np.sum(ra != rb)),
                      "n_differs_with_tie_at_k": int(np.sum(diff & tie)), "n_cost_differs": int(np.sum(a.ndis != b.ndis))})
        log(f"  k=10 vs k=ef at ef={ef}: set differs {int(diff.sum())}, recall differs {int(np.sum(ra != rb))}, "
            f"of which tie at rank k {int(np.sum(diff & tie))}")
    out.csv(krows, "k_vs_kout_check.csv")
    log("dense curve checked against the trace")
    out.csv([{"ef": int(e), "mean_recall": float(R[i].mean()), "frac_lt_0.8": float((R[i] < 0.8).mean()),
              "p5_recall": float(np.quantile(R[i], 0.05, method="lower")), "mean_ndis": float(N[i].mean())}
             for i, e in enumerate(efs)], "dense_fixed_curve.csv")

    rows = []
    nq = len(ds.queries)
    for resume in (False, True):
        B = part_b(tr, k, cfg["policies"], "sift1m", cfg["n_splits"], cfg["seed"], resume=resume)
        # part_b draws its splits from default_rng(seed); reproduce them to evaluate the
        # dense fixed curve on exactly the same test queries
        rng = np.random.default_rng(cfg["seed"])
        tests = []
        for _ in range(cfg["n_splits"]):
            perm = rng.permutation(nq)
            tests.append(perm[nq // 2:])
        for b in B:
            if b["policy"] == "fixed":
                continue
            te = tests[b["split"]]
            c = N[:, te].mean(1)
            mr = R[:, te].mean(1)
            f8 = (R[:, te] < 0.8).mean(1)
            if b["mean_ndis"] > c.max():
                continue
            mi, mc = _match(b["mean_ndis"], c, mr)
            fi, fc = _match(b["mean_ndis"], c, f8)
            rows.append({k_: b[k_] for k_ in ("split", "mode", "policy", "signal", "ef0", "ef1", "rate_target",
                                              "mean_recall", "frac_lt_0.8", "mean_ndis", "escalation_rate",
                                              "fixed_mean_recall_interp", "fixed_frac_lt_0.8_interp")}
                        | {"dense_fixed_mean_recall": mi, "dense_fixed_mean_recall_cons": mc,
                           "dense_fixed_frac_lt_0.8": fi, "dense_fixed_frac_lt_0.8_cons": fc,
                           "gain_mean_dense": b["mean_recall"] - mi,
                           "gain_frac_lt_0.8_dense": fi - b["frac_lt_0.8"]})
    out.csv(rows, "dense_matched.csv")
    import pandas as pd

    d = pd.DataFrame(rows)
    g = d.groupby(["mode", "policy", "signal"]).agg(frac_configs_positive=("gain_mean_dense", lambda x: float((x > 0).mean())),
                                          best_gain=("gain_mean_dense", "max")).reset_index()
    for r in g.itertuples():
        log(f"  {r.mode:8s} {r.signal:11s} positive={r.frac_configs_positive:.3f} best={r.best_gain:+.4f}")
    out.finish()
