"""E6c: which part of FAISS's HNSW search breaks prefix-monotonicity?

E6 found that recall@10 *decreases* with ef for 0.06% of SIFT queries when
searching with FAISS, and E6b showed that none of these drops are distance
ties. The proposition in MATH.md section 10 is about the textbook best-first
loop (unbounded candidate heap; stop when the closest candidate is farther
than the worst of ef results). FAISS's layer-0 search has two switches that
depart from it:

* ``bounded_queue``           - candidate heap capped at ef (a MinimaxHeap),
* ``check_relative_distance`` - stop once ef processed candidates are closer
                                than the current one.

This experiment counts recall decreases on a dense ef grid for all four
combinations, and checks the textbook loop (``resumable_hnsw``) on the queries
that violate monotonicity under FAISS's defaults.

Outputs (results/e6c_faiss_variants/): variants.csv, loop_on_violators.csv
"""

from __future__ import annotations

import faiss
import numpy as np

from _common import Out, log
from e4_adaptive import _dataset
from vectorproof.adaptive.resumable_hnsw import HNSWGraph
from vectorproof.indexes import make_index
from vectorproof.metrics import recall_per_query
from vectorproof.utils import cached_ground_truth, set_threads


def _faiss_recall(ix, q, gt, k, ef, bq, crd):
    p = faiss.SearchParametersHNSW()
    p.efSearch = int(ef)
    p.bounded_queue = bool(bq)
    p.check_relative_distance = bool(crd)
    faiss.cvar.hnsw_stats.reset()
    _, I = ix._index.search(np.ascontiguousarray(q, np.float32), k, params=p)
    nd = faiss.cvar.hnsw_stats.ndis / len(q)
    return recall_per_query(ix._ids[I], gt, k), I, nd


def run(cfg):
    out = Out("e6c_faiss_variants", cfg)
    k = 10
    set_threads(12)
    ds = _dataset(cfg["data"])
    _, I100 = cached_ground_truth(ds.base, ds.queries, 100, ds.metric)
    gt = I100[:, :k]
    ix = make_index("faiss-hnsw", ds.d, ds.metric, **cfg["hnsw"])
    log("build HNSW")
    ix.build(ds.base)
    efs = list(range(cfg["ef_min"], cfg["ef_max"] + 1))
    rows, R_default, I_default = [], None, {}
    for bq in (True, False):
        for crd in (True, False):
            R = np.zeros((len(efs), len(ds.queries)), np.float32)
            nds = []
            for i, ef in enumerate(efs):
                R[i], I, nd = _faiss_recall(ix, ds.queries, gt, k, ef, bq, crd)
                nds.append(nd)
                if bq and crd and ef in cfg["loop_check_ef"]:
                    I_default[ef] = I
            dec = np.diff(R, axis=0) < -1e-12
            viol = dec.any(0)
            rows.append({"bounded_queue": bq, "check_relative_distance": crd,
                         "frac_queries_with_decrease": float(viol.mean()), "n_queries_with_decrease": int(viol.sum()),
                         "n_decreasing_steps": int(dec.sum()),
                         "mean_recall_ef_min": float(R[0].mean()), "mean_recall_ef_max": float(R[-1].mean()),
                         "mean_ndis_ef_min": nds[0], "mean_ndis_ef_max": nds[-1]})
            log(f"bounded_queue={bq} check_rel_dist={crd}: {int(viol.sum())} queries decrease "
                f"({int(dec.sum())} steps); R@10 ef={efs[0]}: {R[0].mean():.4f}, ef={efs[-1]}: {R[-1].mean():.4f}")
            if bq and crd:
                R_default = R
    out.csv(rows, "variants.csv")

    # the textbook loop on FAISS-default violators (plus a control sample)
    viol = np.where((np.diff(R_default, axis=0) < -1e-12).any(0))[0]
    rng = np.random.default_rng(0)
    ctrl = rng.choice(np.setdiff1d(np.arange(len(ds.queries)), viol), cfg["n_control"], replace=False)
    g = HNSWGraph(ix)
    lrows = []
    for kind, qs in (("faiss_violator", viol), ("control", ctrl)):
        for qi in qs:
            rec = []
            for ef in efs:
                _, ids = g.start(ds.queries[qi]).run(ef).topk(k)
                rec.append(float(len(set(ids.tolist()) & set(gt[qi].tolist())) / k))
            rec = np.array(rec)
            same = {f"same_ids_as_faiss_ef{ef}": bool(np.array_equal(
                np.sort(g.start(ds.queries[qi]).run(ef).topk(k)[1]), np.sort(ix._ids[I_default[ef][qi]])))
                for ef in cfg["loop_check_ef"]}
            lrows.append({"query": int(qi), "kind": kind, "loop_monotone": bool(np.all(np.diff(rec) >= -1e-12)),
                          "faiss_monotone": bool(np.all(np.diff(R_default[:, qi]) >= -1e-12)), **same})
    lr = out.csv(lrows, "loop_on_violators.csv")

    # Where does the textbook loop itself break? Compare expansion sequences of
    # consecutive-ef runs and look for exact distance ties at the divergence.
    drows = []
    for qi in lr.loc[~lr["loop_monotone"].astype(bool), "query"].tolist():
      try:
          rec = [float(len(set(g.start(ds.queries[qi]).run(ef).topk(k)[1].tolist()) & set(gt[qi].tolist())) / k) for ef in efs]
          for j in range(len(efs) - 1):
              if rec[j + 1] >= rec[j] - 1e-12:
                  continue
              s0, s1 = g.start(ds.queries[qi]).run(efs[j]), g.start(ds.queries[qi]).run(efs[j + 1])
              o0, o1 = s0.order, s1.order
              div = next((t for t in range(min(len(o0), len(o1))) if o0[t][1] != o1[t][1]), None)
              prefix_ok = div is None and len(o1) >= len(o0)
              tie = None
              if div is not None:
                  tie = bool(np.isclose(o0[div][0], o1[div][0], rtol=0, atol=0))
              # any exact ties among all distances the larger run computed?
              seen = sorted(d for d, _ in s1.order)
              n_ties_expanded = int(np.sum(np.diff(seen) == 0))
              drows.append({"query": int(qi), "ef0": efs[j], "ef1": efs[j + 1], "recall0": rec[j], "recall1": rec[j + 1],
                            "expansion_prefix_holds": prefix_ok, "first_divergence": div,
                            "divergence_is_exact_tie": tie, "n_expanded_0": len(o0), "n_expanded_1": len(o1),
                            "exact_ties_among_expanded": n_ties_expanded})
              log(f"  loop drop q={qi} ef {efs[j]}->{efs[j+1]}: prefix holds={prefix_ok}, divergence at {div}, exact tie={tie}")
      except Exception as e:  # analysis must not abort the run
        log(f"  divergence analysis failed for q={qi}: {e!r}")
    out.csv(drows, "loop_divergence.csv")
    for kind, h in lr.groupby("kind"):
        log(f"textbook loop on {kind} ({len(h)} queries): monotone for {int(h.loop_monotone.sum())}; "
            + ", ".join(f"{c}: {h[c].mean():.3f}" for c in h.columns if c.startswith("same_ids")))
    out.finish()
