"""Per-query hardness measures from the literature, computed from *exact* k-NN.

These are diagnostic quantities: they use ground truth and are therefore not
available to an index at query time. The adaptive module defines separate,
observable proxies.

* **Local intrinsic dimensionality (LID)**, maximum-likelihood estimator of
  Levina & Bickel (2004) in the form popularised by Amsaleg et al. (2015):

      LID(q) = - ( (1/k) Σ_{i=1..k} ln( r_i / r_k ) )^{-1},

  where r_i is the (non-squared) Euclidean distance to the i-th neighbour.
  Aumüller & Ceccarello (2019) showed that high-LID queries are harder for
  ANN indexes.
* **Relative contrast** (He, Kumar & Chang, 2012): RC(q) = E_x[ r(q,x) ] / r_1,
  the mean distance to the data divided by the nearest-neighbour distance;
  RC close to 1 means "nearest" is barely nearer than average (Beyer et al.,
  1999). We estimate the numerator from a uniform sample of the base set.
* **Expansion** (used e.g. by Aumüller & Ceccarello): r_{2k} / r_k.
"""

from __future__ import annotations

import warnings

import numpy as np


def _euclid(d_sq: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.asarray(d_sq, dtype=np.float64), 0.0))


def lid_mle(true_sq_dists: np.ndarray, k: int | None = None, eps: float = 1e-12) -> np.ndarray:
    """LID estimate per query from sorted *squared* L2 neighbour distances.

    Distances equal to zero (query coincides with a base point) are dropped
    from the sum; if r_k == 0 the LID is undefined and NaN is returned.
    """
    r = _euclid(true_sq_dists)
    k = r.shape[1] if k is None else k
    if k < 2:
        raise ValueError("LID needs k >= 2")
    r = r[:, :k]
    rk = r[:, -1:]
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        logs = np.log(np.maximum(r, eps) / np.maximum(rk, eps))
        logs = np.where(r > eps, logs, np.nan)
        m = np.nanmean(logs[:, :-1], axis=1)  # last term is ln(1) = 0
        m = m * (k - 1) / k  # mean over all k terms, the k-th contributing 0
        lid = -1.0 / m
    lid[(rk[:, 0] <= eps) | ~np.isfinite(lid)] = np.nan
    return lid


def relative_contrast(
    base: np.ndarray, queries: np.ndarray, true_sq_dists: np.ndarray, sample: int = 2000, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(base)
    idx = rng.choice(n, min(sample, n), replace=False)
    xs = np.asarray(base[idx], dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    d2 = (q**2).sum(1)[:, None] - 2 * q @ xs.T + (xs**2).sum(1)[None, :]
    mean_d = _euclid(d2).mean(1)
    r1 = _euclid(true_sq_dists[:, 0])
    with np.errstate(divide="ignore"):
        return np.where(r1 > 0, mean_d / r1, np.inf)


def expansion(true_sq_dists: np.ndarray, k: int = 10) -> np.ndarray:
    r = _euclid(true_sq_dists)
    if r.shape[1] < 2 * k:
        raise ValueError(f"need at least 2k={2 * k} neighbour distances")
    with np.errstate(divide="ignore", invalid="ignore"):
        return r[:, 2 * k - 1] / r[:, k - 1]
