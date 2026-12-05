"""Observable query-difficulty signals.

All signals here are computed *only* from what a search returns (candidate
distances, results at different budgets) - never from ground truth. They are
heuristics: none of them certifies correctness for graph indexes (for HNSW no
such certificate is known, and Indyk & Xu (2023) construct instances on which
HNSW needs linear time). The only certificate in this project is the IVF
bisector bound in :mod:`vectorproof.adaptive.ivf_certificate`.

Convention: every signal is oriented so that **larger = predicted harder**.

Signals
-------
``contrast``   r_1 / r_k of the returned list. Near 1 means the k results are
               almost equidistant (low local contrast), the regime in which
               greedy graph search is known to struggle.
``lid_hat``    LID MLE applied to the returned candidate list (top-L, L >= k).
               A biased but cheap proxy for the true LID.
``boundary``   r_k / r_L: how close the k-th result is to the edge of the
               candidate pool. Near 1 means many candidates crowd just behind
               the k-th result, so unseen points are likely nearby too.
``short_walk``  -log(distance computations of the search). Greedy graph search
               that terminates after few expansions may be stuck in a local
               minimum. Added by ``build_trace`` (needs the cost counter).
``instability`` 1 - |top-k(b1) ∩ top-k(b2)| / k between two budgets b1 < b2.
               Requires a second search (its cost is charged to the policy).
"""

from __future__ import annotations

import numpy as np


def to_euclidean(dists: np.ndarray, metric: str = "l2") -> np.ndarray:
    """Convert backend distances (squared L2, or 1-cos) to Euclidean lengths."""
    d = np.asarray(dists, dtype=np.float64)
    if metric == "cosine":
        d = 2.0 * d
    return np.sqrt(np.maximum(d, 0.0))


def contrast(dists: np.ndarray, k: int, metric: str = "l2") -> np.ndarray:
    r = to_euclidean(dists, metric)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = r[:, 0] / r[:, k - 1]
    return np.where(np.isfinite(s), s, 1.0)


def lid_hat(dists: np.ndarray, metric: str = "l2", eps: float = 1e-12) -> np.ndarray:
    r = to_euclidean(dists, metric)
    r = np.where(np.isfinite(r), r, np.nan)
    rl = np.nanmax(r, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(np.maximum(r, eps) / np.maximum(rl, eps))
        logs = np.where(r > eps, logs, np.nan)
        m = np.nanmean(logs, axis=1)
        out = -1.0 / m
    return np.where(np.isfinite(out), out, np.nanmax(out[np.isfinite(out)]) if np.isfinite(out).any() else 0.0)


def boundary(dists: np.ndarray, k: int, metric: str = "l2") -> np.ndarray:
    r = to_euclidean(dists, metric)
    last = np.array([row[np.isfinite(row)][-1] if np.isfinite(row).any() else np.nan for row in r])
    with np.errstate(divide="ignore", invalid="ignore"):
        s = r[:, k - 1] / last
    return np.where(np.isfinite(s), s, 1.0)


def instability(ids_a: np.ndarray, ids_b: np.ndarray, k: int) -> np.ndarray:
    a = np.asarray(ids_a)[:, :k]
    b = np.asarray(ids_b)[:, :k]
    out = np.empty(len(a))
    for i in range(len(a)):
        out[i] = 1.0 - np.intersect1d(a[i], b[i]).size / k
    return out


SIGNALS_SINGLE = ("contrast", "lid_hat", "boundary")


def single_search_signals(dists: np.ndarray, k: int, metric: str = "l2") -> dict[str, np.ndarray]:
    """All signals that need only one search's candidate list."""
    return {
        "contrast": contrast(dists, k, metric),
        "lid_hat": lid_hat(dists, metric),
        "boundary": boundary(dists, k, metric),
    }


# ----------------------------------------------------------- tiny logistic model
class LogisticRisk:
    """L2-regularised logistic regression (no scikit-learn dependency).

    Fitted on a *calibration* query set to predict P(recall < target) from
    standardised signals; then used as a combined risk score on unseen queries.
    """

    def __init__(self, l2: float = 1e-2):
        self.l2 = l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRisk":
        from scipy.optimize import minimize

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-12
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]

        def f(w):
            z = Z @ w
            # log(1 + e^z) - y z, numerically stable
            loss = np.logaddexp(0, z) - y * z
            p = 1 / (1 + np.exp(-z))
            g = Z.T @ (p - y) / len(y) + self.l2 * np.r_[0, w[1:]]
            return loss.mean() + 0.5 * self.l2 * (w[1:] ** 2).sum(), g

        self.w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = np.c_[np.ones(len(X)), (np.asarray(X, dtype=np.float64) - self.mu) / self.sd]
        return Z @ self.w


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties -> 0.5)."""
    from scipy.stats import rankdata

    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(positive, dtype=bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
