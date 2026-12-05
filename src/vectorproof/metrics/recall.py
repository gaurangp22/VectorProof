"""Per-query retrieval-quality metrics.

Two definitions of recall@k are provided.

* **id recall** ``|A_k ∩ T_k| / k`` with T_k the exact top-k ids. Standard, but
  ill-defined under distance ties: if the k-th and (k+1)-th true neighbours are
  equidistant, an index that returns either one is equally correct, yet id
  recall penalises one choice arbitrarily.
* **tie-aware (distance) recall**: the fraction of the k returned items whose
  *exact* distance is ≤ the exact k-th neighbour distance (times 1 + eps).
  This is the definition used by ANN-Benchmarks. Returned distances are always
  recomputed exactly from the vectors (never taken from the index, which may
  report quantised distances), and duplicate returned ids count once.

Both are computed per query; aggregation (mean, quantiles, failure rates) is a
separate step, because the central question of this project is how much the
mean hides.
"""

from __future__ import annotations

import numpy as np

from vectorproof.exact import distances_to_ids


def recall_per_query(approx_ids: np.ndarray, true_ids: np.ndarray, k: int | None = None) -> np.ndarray:
    """Id-based recall@k for each query. ``-1`` entries never match."""
    approx_ids = np.asarray(approx_ids)
    true_ids = np.asarray(true_ids)
    if approx_ids.ndim != 2 or true_ids.ndim != 2 or approx_ids.shape[0] != true_ids.shape[0]:
        raise ValueError("approx_ids and true_ids must be 2-D with equal numbers of rows")
    k = approx_ids.shape[1] if k is None else k
    if k < 1 or k > true_ids.shape[1] or k > approx_ids.shape[1]:
        raise ValueError(f"invalid k={k} for shapes {approx_ids.shape}, {true_ids.shape}")
    a = approx_ids[:, :k]
    t = true_ids[:, :k]
    out = np.empty(a.shape[0])
    for i in range(a.shape[0]):
        ai = a[i][a[i] >= 0]
        out[i] = np.intersect1d(ai, t[i]).size / k
    return out


def tie_aware_recall(
    base: np.ndarray,
    queries: np.ndarray,
    approx_ids: np.ndarray,
    true_dists: np.ndarray,
    k: int | None = None,
    metric: str = "l2",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> np.ndarray:
    """Distance-based recall@k (see module docstring)."""
    approx_ids = np.asarray(approx_ids)
    k = approx_ids.shape[1] if k is None else k
    if k < 1 or k > approx_ids.shape[1] or k > np.asarray(true_dists).shape[1]:
        raise ValueError("invalid k")
    ids = approx_ids[:, :k].copy()
    # count duplicate returned ids once
    for i in range(ids.shape[0]):
        _, first = np.unique(ids[i], return_index=True)
        dup = np.ones(k, bool)
        dup[first] = False
        ids[i, dup] = -1
    d = distances_to_ids(base, queries, ids, metric)
    thr = np.asarray(true_dists, dtype=np.float64)[:, k - 1 : k]
    return ((d <= thr * (1 + rtol) + atol).sum(1)) / k


def failure_rate(recalls: np.ndarray, threshold: float) -> float:
    """Fraction of queries whose recall is strictly below ``threshold``."""
    r = np.asarray(recalls)
    if r.size == 0:
        raise ValueError("empty recall vector")
    return float(np.mean(r < threshold))


def summarize(recalls: np.ndarray, prefix: str = "") -> dict:
    """Mean and tail statistics of a per-query recall vector."""
    r = np.asarray(recalls, dtype=np.float64)
    if r.size == 0:
        raise ValueError("empty recall vector")
    p = prefix
    return {
        f"{p}mean": float(r.mean()),
        f"{p}p1": float(np.quantile(r, 0.01, method="lower")),
        f"{p}p5": float(np.quantile(r, 0.05, method="lower")),
        f"{p}p10": float(np.quantile(r, 0.10, method="lower")),
        f"{p}median": float(np.quantile(r, 0.5, method="lower")),
        f"{p}min": float(r.min()),
        f"{p}frac_lt_0.5": failure_rate(r, 0.5),
        f"{p}frac_lt_0.8": failure_rate(r, 0.8),
        f"{p}frac_lt_0.9": failure_rate(r, 0.9),
        f"{p}frac_perfect": float(np.mean(r >= 1.0 - 1e-12)),
    }


def latency_summary(seconds: np.ndarray) -> dict:
    s = np.asarray(seconds) * 1e3
    return {
        "lat_ms_p50": float(np.percentile(s, 50)),
        "lat_ms_p95": float(np.percentile(s, 95)),
        "lat_ms_p99": float(np.percentile(s, 99)),
        "lat_ms_mean": float(s.mean()),
    }
