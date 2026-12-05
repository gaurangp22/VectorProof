"""Reproducible synthetic dataset generators.

Every generator takes an explicit ``seed`` and returns float32 arrays. Base and
query sets are drawn from *independent* child streams of one
``numpy.random.SeedSequence``, so changing the number of queries never changes
the base set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Dataset:
    name: str
    base: np.ndarray
    queries: np.ndarray
    metric: str = "l2"
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.base.shape[0]

    @property
    def d(self) -> int:
        return self.base.shape[1]


def _streams(seed: int, n: int = 4) -> list[np.random.Generator]:
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def _validate(n: int, d: int, nq: int) -> None:
    if n < 0 or nq < 0:
        raise ValueError("n and n_queries must be non-negative")
    if d < 1:
        raise ValueError("d must be >= 1")


def uniform(n: int, d: int, n_queries: int, seed: int = 0) -> Dataset:
    """i.i.d. uniform on the unit hypercube [0, 1]^d."""
    _validate(n, d, n_queries)
    rb, rq, *_ = _streams(seed)
    return Dataset(
        f"uniform-d{d}",
        rb.random((n, d), dtype=np.float32),
        rq.random((n_queries, d), dtype=np.float32),
        meta={"generator": "uniform", "n": n, "d": d, "seed": seed},
    )


def gaussian(n: int, d: int, n_queries: int, seed: int = 0, anisotropy: float = 0.0) -> Dataset:
    """Zero-mean Gaussian. ``anisotropy`` > 0 gives per-axis std ~ (1+i)^(-anisotropy),
    i.e. a power-law spectrum with lower intrinsic dimension than ``d``."""
    _validate(n, d, n_queries)
    rb, rq, *_ = _streams(seed)
    scale = (1.0 + np.arange(d)) ** (-anisotropy) if anisotropy > 0 else np.ones(d)
    scale = scale.astype(np.float32)
    return Dataset(
        f"gaussian-d{d}" + (f"-a{anisotropy:g}" if anisotropy else ""),
        (rb.standard_normal((n, d), dtype=np.float32) * scale),
        (rq.standard_normal((n_queries, d), dtype=np.float32) * scale),
        meta={"generator": "gaussian", "n": n, "d": d, "seed": seed, "anisotropy": anisotropy},
    )


def _cluster_centres(rng, n_clusters, d, spread):
    return rng.standard_normal((n_clusters, d)).astype(np.float32) * spread


def clustered(
    n: int,
    d: int,
    n_queries: int,
    n_clusters: int = 64,
    cluster_std: float = 1.0,
    centre_spread: float = 4.0,
    seed: int = 0,
    imbalance: float = 0.0,
    query_mode: str = "in",
) -> Dataset:
    """Gaussian mixture.

    ``imbalance`` > 0 draws cluster sizes from a Zipf-like law with exponent
    ``imbalance`` (0 = equal sizes). ``query_mode`` controls the query
    distribution:

    * ``"in"``       - queries from the same mixture (in-distribution);
    * ``"between"``  - midpoints of random pairs of centres plus noise
                       (lie in low-density gaps between clusters);
    * ``"uniform"``  - uniform in the bounding box of the base set;
    * ``"far"``      - in-distribution queries shifted by 3 * centre_spread along
                       a random direction (far outside the data support).
    """
    _validate(n, d, n_queries)
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1")
    rc, rb, rq, rs = _streams(seed)
    centres = _cluster_centres(rc, n_clusters, d, centre_spread)
    w = (1.0 + np.arange(n_clusters)) ** (-imbalance)
    w = w / w.sum()
    lab = rb.choice(n_clusters, size=n, p=w)
    base = centres[lab] + rb.standard_normal((n, d), dtype=np.float32) * cluster_std
    queries = _queries_for(query_mode, rq, centres, w, n_queries, d, cluster_std, centre_spread, base)
    return Dataset(
        f"clustered-d{d}-c{n_clusters}-{query_mode}",
        base.astype(np.float32),
        queries.astype(np.float32),
        meta={
            "generator": "clustered", "n": n, "d": d, "seed": seed, "n_clusters": n_clusters,
            "cluster_std": cluster_std, "centre_spread": centre_spread, "imbalance": imbalance,
            "query_mode": query_mode, "labels": lab,
        },
    )


def _queries_for(mode, rq, centres, w, nq, d, std, spread, base):
    k = len(centres)
    if mode == "in":
        lab = rq.choice(k, size=nq, p=w)
        return centres[lab] + rq.standard_normal((nq, d), dtype=np.float32) * std
    if mode == "between":
        a = rq.integers(0, k, nq)
        b = (a + rq.integers(1, max(k, 2), nq)) % k
        return 0.5 * (centres[a] + centres[b]) + rq.standard_normal((nq, d), dtype=np.float32) * std
    if mode == "uniform":
        if len(base) == 0:
            raise ValueError("uniform queries need a non-empty base")
        lo, hi = base.min(0), base.max(0)
        return lo + rq.random((nq, d), dtype=np.float32) * (hi - lo)
    if mode == "far":
        lab = rq.choice(k, size=nq, p=w)
        direction = rq.standard_normal(d)
        direction /= np.linalg.norm(direction)
        q = centres[lab] + rq.standard_normal((nq, d), dtype=np.float32) * std
        # typical centre norm is spread*sqrt(d); move 3x that far off the support
        return q + (3.0 * spread * np.sqrt(d) * direction).astype(np.float32)
    raise ValueError(f"unknown query_mode {mode!r}")


def sparse(
    n: int, d: int, n_queries: int, density: float = 0.02, seed: int = 0, nonnegative: bool = True
) -> Dataset:
    """High-dimensional sparse vectors (each coordinate non-zero w.p. ``density``).

    Mimics bag-of-words / TF-IDF style data. Stored densely because all
    backends here are dense indexes; the point of the dataset is the
    geometry (near-orthogonality, many near-ties), not sparse storage.
    Rows with no non-zero entry get one random coordinate set to 1.
    """
    _validate(n, d, n_queries)
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1]")
    rb, rq, *_ = _streams(seed)

    def draw(r, m):
        mask = r.random((m, d)) < density
        vals = r.exponential(1.0, (m, d)) if nonnegative else r.standard_normal((m, d))
        x = (mask * vals).astype(np.float32)
        empty = ~mask.any(1)
        if empty.any():
            x[np.where(empty)[0], r.integers(0, d, empty.sum())] = 1.0
        return x

    return Dataset(
        f"sparse-d{d}-p{density:g}",
        draw(rb, n),
        draw(rq, n_queries),
        metric="cosine",
        meta={"generator": "sparse", "n": n, "d": d, "seed": seed, "density": density},
    )


def drifting_mixture(
    n_phases: int,
    n_per_phase: int,
    d: int,
    n_queries: int,
    n_clusters: int = 32,
    shift: float = 1.0,
    cluster_std: float = 1.0,
    centre_spread: float = 4.0,
    seed: int = 0,
) -> list[Dataset]:
    """A sequence of mixtures whose centres move by ``shift * centre_spread``
    per phase along random directions (a controlled distribution shift).

    ``shift = 0`` gives stationary data; ``shift >= 1`` moves every centre by
    roughly the inter-centre scale per phase, so later phases occupy regions the
    first phase never covered. Queries of phase t follow phase t's mixture.
    """
    if n_phases < 1:
        raise ValueError("n_phases must be >= 1")
    rc, rb, rq, rs = _streams(seed)
    centres = _cluster_centres(rc, n_clusters, d, centre_spread)
    out = []
    for t in range(n_phases):
        if t > 0:
            step = rs.standard_normal((n_clusters, d)).astype(np.float32)
            step /= np.linalg.norm(step, axis=1, keepdims=True)
            # inter-centre distances scale as centre_spread*sqrt(2d)
            centres = centres + step * (shift * centre_spread * np.sqrt(d))
        lab = rb.integers(0, n_clusters, n_per_phase)
        base = centres[lab] + rb.standard_normal((n_per_phase, d), dtype=np.float32) * cluster_std
        ql = rq.integers(0, n_clusters, n_queries)
        q = centres[ql] + rq.standard_normal((n_queries, d), dtype=np.float32) * cluster_std
        out.append(
            Dataset(
                f"drift-phase{t}", base.astype(np.float32), q.astype(np.float32),
                meta={"phase": t, "shift": shift, "seed": seed, "centres": centres.copy()},
            )
        )
    return out
