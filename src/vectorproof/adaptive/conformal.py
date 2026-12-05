"""Conformal search-budget selection with a distribution-free tail guarantee.

Goal: choose ef so that a *future* query attains recall@k >= r* with
probability at least 1 - alpha, under the single assumption that calibration and
test queries are exchangeable (e.g. i.i.d. from one query distribution).

Ingredients
-----------
1. **Monotonicity.** By prefix-monotonicity of HNSW layer-0 search
   (docs/MATH.md §10), a query's result set at a larger ef is the top-k of a
   superset of the visited points, so (ties aside) recall is non-decreasing in
   ef. Hence each query has a well-defined *required budget*
   ``ef*(q) = min{ef in grid : recall(q, ef) >= r*}`` (+inf if never reached), and
   ``recall(q, ef) >= r*  <=>  ef >= ef*(q)``. E6 checks the monotonicity on SIFT.
2. **Split conformal quantile.** With calibration values ef*_1..ef*_n, the
   ⌈(n+1)(1-alpha)⌉-th smallest value ef^ satisfies P(ef*(q_new) <= ef^) >= 1-alpha
   (Vovk et al. 2005; Lei et al. 2018). Choosing ef = ef^ is the *non-adaptive*
   baseline with the guarantee.
3. **Mondrian (group-conditional) calibration.** Queries are assigned to B bins
   by an observable stage-0 risk score (computed at ef0, before choosing the
   final budget), using bin edges fixed on a separate *training* split. Running
   (2) inside each bin gives P(recall >= r* | bin) >= 1-alpha for every bin, hence
   also marginally. Easy bins receive small budgets and hard bins large ones.
   The final budget is max(ef0, ef_b). With resumable search that costs
   exactly ndis(max(ef0, ef_b)).

The guarantee is about the *query distribution*, not about any individual
query, and it is void if test queries are not exchangeable with calibration
queries (e.g. under distribution shift; see the OOD discussion in REPORT.md).
"""

from __future__ import annotations

import math

import numpy as np


def required_budget(recall_by_ef: dict[int, np.ndarray], target: float) -> np.ndarray:
    """Per-query smallest ef in the grid whose recall reaches ``target`` (inf if none)."""
    efs = sorted(recall_by_ef)
    nq = len(recall_by_ef[efs[0]])
    out = np.full(nq, np.inf)
    for ef in reversed(efs):  # descending: last assignment = smallest qualifying ef
        ok = recall_by_ef[ef] >= target - 1e-12
        out[ok] = ef
    return out


def monotonicity_violations(recall_by_ef: dict[int, np.ndarray]) -> float:
    """Fraction of queries whose recall ever *decreases* as ef grows."""
    efs = sorted(recall_by_ef)
    R = np.stack([recall_by_ef[e] for e in efs], 1)
    return float(np.mean((np.diff(R, axis=1) < -1e-12).any(1)))


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = v.size
    if n == 0:
        return np.inf
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    r = math.ceil((n + 1) * (1 - alpha))
    return float(v[r - 1]) if r <= n else np.inf


class MondrianBudget:
    """Bin queries by a risk score and calibrate one conformal budget per bin."""

    def __init__(self, n_bins: int, alpha: float, grid: list[int]):
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        self.n_bins, self.alpha = n_bins, alpha
        self.grid = sorted(grid)

    def set_edges(self, train_scores: np.ndarray) -> "MondrianBudget":
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = np.quantile(train_scores, qs) if self.n_bins > 1 else np.array([])
        return self

    def bins(self, scores: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges, scores, side="right")

    def calibrate(self, cal_scores: np.ndarray, cal_required: np.ndarray) -> "MondrianBudget":
        b = self.bins(cal_scores)
        self.budget = np.array([conformal_quantile(cal_required[b == i], self.alpha) for i in range(self.n_bins)])
        self.bin_counts = np.bincount(b, minlength=self.n_bins)
        return self

    def predict(self, scores: np.ndarray, ef0: int) -> np.ndarray:
        """Final ef per query: max(ef0, bin budget); +inf where the bin has no finite budget."""
        e = self.budget[self.bins(scores)]
        return np.where(np.isfinite(e), np.maximum(e, ef0), np.inf)
