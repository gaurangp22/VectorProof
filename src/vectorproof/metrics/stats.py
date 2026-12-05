"""Uncertainty quantification for retrieval metrics.

Two kinds of uncertainty matter here and are reported separately:

1. *Query sampling* - the evaluation queries are a finite sample from a query
   distribution. Handled by bootstrap CIs over queries and by distribution-free
   order-statistic CIs for quantiles (e.g. the 5th-percentile recall).
2. *Construction randomness* - HNSW insertion order, k-means initialisation.
   Handled by repeating index construction across seeds and reporting the
   across-seed mean and standard deviation.

Distribution-free quantile CI
-----------------------------
For i.i.d. samples X_1..X_n with order statistics X_(1) <= ... <= X_(n) and
population p-quantile ξ_p, for integers l < u

    P(X_(l) <= ξ_p <= X_(u)) >= P(l <= B < u),  B ~ Binomial(n, p),

with equality for continuous distributions (for discrete ones - per-query
recall takes values in {0, 1/k, ..., 1} - the interval is conservative). We
choose l, u symmetric in tail probability. This needs no distributional
assumption, unlike a normal-approximation interval, and is the right tool for
statements such as "with 95% confidence the 5th-percentile recall is at least
0.7".
"""

from __future__ import annotations

import numpy as np
from scipy import stats as _st


def bootstrap_ci(
    values: np.ndarray, stat=np.mean, n_boot: int = 2000, conf: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap CI. Returns (estimate, low, high)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("empty input")
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1)")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, (n_boot, v.size))
    boots = np.apply_along_axis(stat, 1, v[idx]) if stat is not np.mean else v[idx].mean(1)
    a = (1 - conf) / 2
    return float(stat(v)), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, stat=np.mean, n_boot: int = 2000, conf: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """CI of stat(a) - stat(b) where a[i], b[i] are measured on the same query i."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be non-empty and of equal shape")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, (n_boot, a.size))
    if stat is np.mean:
        boots = a[idx].mean(1) - b[idx].mean(1)
    else:
        boots = np.array([stat(a[i]) - stat(b[i]) for i in idx])
    al = (1 - conf) / 2
    return float(stat(a) - stat(b)), float(np.quantile(boots, al)), float(np.quantile(boots, 1 - al))


def quantile_ci(values: np.ndarray, p: float, conf: float = 0.95) -> tuple[float, float, float]:
    """Distribution-free CI for the p-quantile via order statistics.

    Returns (point estimate, low, high). ``low``/``high`` are -inf/+inf when the
    sample is too small to bound that side at the requested confidence.
    """
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = v.size
    if n == 0:
        raise ValueError("empty input")
    if not 0 < p < 1 or not 0 < conf < 1:
        raise ValueError("p and conf must be in (0, 1)")
    a = (1 - conf) / 2
    # l: largest l with P(B < l) <= a  ->  X_(l) <= ξ_p w.p. >= 1-a
    # u: smallest u with P(B >= u) <= a ->  X_(u) >= ξ_p w.p. >= 1-a
    l = int(_st.binom.ppf(a, n, p))  # P(B <= l) >= a; step down to P(B <= l-1) < a
    while l > 0 and _st.binom.cdf(l - 1, n, p) > a:
        l -= 1
    u = int(_st.binom.ppf(1 - a, n, p)) + 1
    point = float(np.quantile(v, p, method="lower"))
    low = float(v[l - 1]) if l >= 1 else -np.inf
    high = float(v[u - 1]) if u <= n else np.inf
    return point, low, high


def lower_confidence_bound_quantile(values: np.ndarray, p: float, conf: float = 0.95) -> float:
    """One-sided: a value L with P(L <= ξ_p) >= conf (distribution-free)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = v.size
    if n == 0:
        raise ValueError("empty input")
    # largest l such that P(B <= l-1) <= 1-conf, B~Bin(n,p)
    l = int(_st.binom.ppf(1 - conf, n, p))
    while l > 0 and _st.binom.cdf(l - 1, n, p) > 1 - conf:
        l -= 1
    return float(v[l - 1]) if l >= 1 else -np.inf


def min_queries_for_quantile_bound(p: float, conf: float = 0.95) -> int:
    """Smallest n for which a one-sided distribution-free lower bound on the
    p-quantile exists at all: need P(B <= 0) = (1-p)^n <= 1-conf."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    return int(np.ceil(np.log(1 - conf) / np.log(1 - p)))


def seed_aggregate(values: list[float]) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n": int(v.size)}
