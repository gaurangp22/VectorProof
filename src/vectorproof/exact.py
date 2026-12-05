"""Exact (brute-force) k-nearest-neighbour search in NumPy.

This module is the *ground truth* of the whole framework, so it is deliberately
independent of every approximate backend: it imports neither FAISS nor usearch.

Algorithm
---------
For squared Euclidean distance we use the expansion

    ||q - x||^2 = ||q||^2 - 2 <q, x> + ||x||^2,

which turns the distance matrix of a query batch Q (b x d) against the base X
(n x d) into one matrix product Q X^T plus two rank-one corrections. The matrix
product is done in float32 BLAS for speed; float32 cancellation can perturb
near-equal distances, so we

1. take the best ``k + oversample`` candidates per query from the float32
   matrix (``argpartition``, O(n) per query), then
2. recompute the distances of those candidates *directly* as ||q - x||^2 in
   float64 and sort them by the key (distance, id).

Sorting by (distance, id) makes the output fully deterministic when distances
tie (duplicate vectors, symmetric configurations): among equidistant points the
smaller id wins.

Cosine similarity is handled by L2-normalising X and Q; then
``||q - x||^2 = 2 - 2 cos(q, x)``, so the cosine ranking equals the L2 ranking of
the normalised vectors. We report cosine *distance* ``1 - cos`` so that, for both
metrics, smaller is better.

Complexity
----------
Time  O(|Q| * n * d) multiply-adds for the product, plus O(|Q| * n) selection
      and O(|Q| * (k + s) * (d + log(k + s))) for the float64 re-rank.
Space O(b * n) floats for one batch of the distance matrix; ``batch_size`` b is
      chosen so that this stays below ``memory_budget_mb``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METRICS = ("l2", "cosine")


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return a float32 copy of ``x`` with unit-norm rows (zero rows stay zero)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def pairwise_distances(q: np.ndarray, x: np.ndarray, metric: str = "l2") -> np.ndarray:
    """Exact float64 distance matrix (reference implementation, O(|q| n d) memory).

    ``l2`` returns *squared* Euclidean distance; ``cosine`` returns 1 - cos.
    Intended for tests and small re-ranking problems, not for large n.
    """
    _check_metric(metric)
    q = np.asarray(q, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if metric == "cosine":
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return 1.0 - q @ x.T
    diff = q[:, None, :] - x[None, :, :]
    return np.einsum("ijk,ijk->ij", diff, diff)


def distances_to_ids(
    x: np.ndarray, q: np.ndarray, ids: np.ndarray, metric: str = "l2"
) -> np.ndarray:
    """Exact float64 distance from each query q[i] to the base rows ``ids[i, :]``.

    Entries of ``ids`` equal to -1 (a backend returning fewer than k results)
    get distance +inf. Used to *re-score* approximate results independently of
    the distances an index reports (IVF-PQ reports quantised distances).
    """
    _check_metric(metric)
    ids = np.asarray(ids)
    out = np.full(ids.shape, np.inf, dtype=np.float64)
    valid = ids >= 0
    if not valid.any():
        return out
    qq = np.asarray(q, dtype=np.float64)
    if metric == "cosine":
        qq = qq / np.maximum(np.linalg.norm(qq, axis=1, keepdims=True), 1e-12)
    for i in range(ids.shape[0]):
        sel = ids[i, valid[i]]
        if sel.size == 0:
            continue
        xs = np.asarray(x[sel], dtype=np.float64)
        if metric == "cosine":
            xs = xs / np.maximum(np.linalg.norm(xs, axis=1, keepdims=True), 1e-12)
            out[i, valid[i]] = 1.0 - xs @ qq[i]
        else:
            diff = xs - qq[i]
            out[i, valid[i]] = np.einsum("ij,ij->i", diff, diff)
    return out


def _check_metric(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")


@dataclass
class ExactSearch:
    """Brute-force k-NN index over a fixed base set.

    Parameters
    ----------
    base:
        (n, d) array of base vectors. ``n`` may be zero; searching then raises.
    metric:
        ``"l2"`` (squared Euclidean) or ``"cosine"`` (1 - cosine similarity).
    oversample:
        Extra float32 candidates re-ranked in float64 (see module docstring).
    memory_budget_mb:
        Upper bound on the size of one batch of the float32 distance matrix.
    """

    base: np.ndarray
    metric: str = "l2"
    oversample: int = 32
    memory_budget_mb: float = 512.0

    def __post_init__(self) -> None:
        _check_metric(self.metric)
        base = np.asarray(self.base)
        if base.ndim != 2:
            raise ValueError(f"base must be 2-D, got shape {base.shape}")
        if self.oversample < 0:
            raise ValueError("oversample must be >= 0")
        self._raw = base
        self._x = normalize_rows(base) if self.metric == "cosine" else np.ascontiguousarray(base, dtype=np.float32)
        self._sqnorm = np.einsum("ij,ij->i", self._x, self._x).astype(np.float32)

    @property
    def n(self) -> int:
        return self._x.shape[0]

    @property
    def d(self) -> int:
        return self._x.shape[1]

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (distances, ids), each (n_queries, k), sorted by (distance, id)."""
        q = np.asarray(queries)
        if q.ndim != 2:
            raise ValueError(f"queries must be 2-D, got shape {q.shape}")
        if q.shape[1] != self.d:
            raise ValueError(f"query dim {q.shape[1]} != base dim {self.d}")
        if self.n == 0:
            raise ValueError("cannot search an empty base set")
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        if k > self.n:
            raise ValueError(f"k={k} exceeds the number of base vectors n={self.n}")
        if not np.all(np.isfinite(q)):
            raise ValueError("queries contain NaN or inf")

        qf = normalize_rows(q) if self.metric == "cosine" else np.ascontiguousarray(q, dtype=np.float32)
        nq = qf.shape[0]
        c = min(self.n, k + self.oversample)
        bytes_per_row = 4 * self.n
        batch = max(1, int(self.memory_budget_mb * 2**20 // max(bytes_per_row, 1)))

        out_d = np.empty((nq, k), dtype=np.float64)
        out_i = np.empty((nq, k), dtype=np.int64)
        x64 = None  # lazily materialised float64 view for re-ranking
        for s in range(0, nq, batch):
            qb = qf[s : s + batch]
            # float32 candidate generation: ||x||^2 - 2 q.x  (||q||^2 is a per-row constant)
            scores = self._sqnorm[None, :] - 2.0 * (qb @ self._x.T)
            if c < self.n:
                cand = np.argpartition(scores, c - 1, axis=1)[:, :c]
            else:
                cand = np.broadcast_to(np.arange(self.n), (qb.shape[0], self.n)).copy()
            # float64 exact re-rank of the candidates
            if x64 is None:
                x64 = self._x.astype(np.float64)
            xc = x64[cand]  # (b, c, d)
            diff = xc - qb.astype(np.float64)[:, None, :]
            dist = np.einsum("bcd,bcd->bc", diff, diff)
            # lexicographic sort by (distance, id): primary key last in lexsort
            order = np.lexsort((cand, dist), axis=1)[:, :k]
            out_i[s : s + batch] = np.take_along_axis(cand, order, axis=1)
            out_d[s : s + batch] = np.take_along_axis(dist, order, axis=1)

        if self.metric == "cosine":
            out_d = out_d / 2.0  # ||a-b||^2 = 2 - 2cos  =>  1 - cos = ||a-b||^2 / 2
        return out_d, out_i


def exact_knn(
    base: np.ndarray, queries: np.ndarray, k: int, metric: str = "l2", **kw
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper: ``ExactSearch(base, metric).search(queries, k)``."""
    return ExactSearch(base, metric=metric, **kw).search(queries, k)
