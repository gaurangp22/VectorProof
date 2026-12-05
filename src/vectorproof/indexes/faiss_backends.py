"""FAISS-based backends: exact Flat reference, HNSW, IVF-Flat, IVF-PQ.

Cosine similarity is implemented by L2-normalising vectors and searching with
squared L2, which gives the identical ranking because ||a-b||^2 = 2 - 2cos(a,b)
for unit vectors. Reported distances are converted to 1 - cos.

Distance-computation counts come from FAISS's global statistics objects
(``faiss.cvar.hnsw_stats.ndis`` and ``faiss.cvar.indexIVF_stats.ndis``). These
are process-global, so cost measurement is only meaningful when one search runs
at a time (the harness guarantees this).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import faiss
import numpy as np

from vectorproof.exact import normalize_rows
from vectorproof.indexes.base import ANNIndex, Capabilities


def _prep(x: np.ndarray, metric: str) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    return normalize_rows(x) if metric == "cosine" else x


def _post(D: np.ndarray, metric: str) -> np.ndarray:
    return D / 2.0 if metric == "cosine" else D


def _check_metric(metric: str) -> None:
    if metric not in ("l2", "cosine"):
        raise ValueError(f"unknown metric {metric!r}")


# --------------------------------------------------------------------------- Flat
@dataclass
class FaissFlat(ANNIndex):
    """FAISS exhaustive search. Used only as a cross-check of the NumPy engine."""

    name = "faiss-flat"
    capabilities = Capabilities(True, True, False, True, "IndexFlat + external id map")

    def __post_init__(self) -> None:
        _check_metric(self.metric)
        self._index = faiss.IndexIDMap2(faiss.IndexFlatL2(self.dim))

    def build(self, x, ids=None) -> float:
        x = _prep(x, self.metric)
        ids = np.arange(len(x), dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
        t0 = time.perf_counter()
        self._index = faiss.IndexIDMap2(faiss.IndexFlatL2(self.dim))
        self._index.add_with_ids(x, ids)
        return time.perf_counter() - t0

    def _add(self, x, ids):
        self._index.add_with_ids(_prep(x, self.metric), ids)

    def _remove(self, ids):
        return int(self._index.remove_ids(ids))

    def _search_batch(self, q, k, params):
        D, I = self._index.search(_prep(q, self.metric), k)
        return _post(D, self.metric), I, float(self.ntotal) * len(q)

    @property
    def ntotal(self):
        return int(self._index.ntotal)

    def memory_bytes(self):
        return int(faiss.serialize_index(self._index).nbytes)


# --------------------------------------------------------------------------- HNSW
@dataclass
class FaissHNSW(ANNIndex):
    """FAISS IndexHNSWFlat (Malkov & Yashunin, 2016/2020).

    Parameters: ``M`` (graph degree; layer 0 uses 2M), ``ef_construction``,
    and per-search ``ef_search``. FAISS HNSW supports incremental insertion but
    **no deletion** (``remove_ids`` raises); we declare that honestly.
    External ids are mapped through an array because IndexHNSW does not store ids.
    """

    M: int = 16
    ef_construction: int = 200
    name = "faiss-hnsw"
    capabilities = Capabilities(True, False, False, True, "no remove_ids in FAISS HNSW")

    def __post_init__(self) -> None:
        _check_metric(self.metric)
        if self.M < 2 or self.ef_construction < 1:
            raise ValueError("M must be >= 2 and ef_construction >= 1")
        self._new()

    def _new(self):
        self._index = faiss.IndexHNSWFlat(self.dim, self.M)
        self._index.hnsw.efConstruction = self.ef_construction
        self._ids = np.empty(0, dtype=np.int64)

    def build(self, x, ids=None) -> float:
        self._new()
        ids = np.arange(len(x), dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
        t0 = time.perf_counter()
        self._add(np.ascontiguousarray(x, dtype=np.float32), ids)
        return time.perf_counter() - t0

    def _add(self, x, ids):
        self._index.add(_prep(x, self.metric))
        self._ids = np.concatenate([self._ids, ids])

    def _search_batch(self, q, k, params):
        ef = int(params.get("ef_search", 64))
        if ef < 1:
            raise ValueError("ef_search must be >= 1")
        sp = faiss.SearchParametersHNSW(efSearch=ef)
        faiss.cvar.hnsw_stats.reset()
        D, I = self._index.search(_prep(q, self.metric), k, params=sp)
        nd = float(faiss.cvar.hnsw_stats.ndis)
        ext = np.where(I >= 0, self._ids[np.maximum(I, 0)], -1)
        return _post(D, self.metric), ext, nd

    @property
    def ntotal(self):
        return int(self._index.ntotal)

    def memory_bytes(self):
        return int(faiss.serialize_index(self._index).nbytes) + self._ids.nbytes

    def describe(self):
        return {**super().describe(), "M": self.M, "ef_construction": self.ef_construction}


# --------------------------------------------------------------------------- IVF
@dataclass
class FaissIVFFlat(ANNIndex):
    """Inverted file with exact (uncompressed) residual-free storage.

    k-means with ``nlist`` centroids partitions space into Voronoi cells; a
    query scans the ``nprobe`` cells whose centroids are nearest. Training is
    required; after training, insertion and deletion (``remove_ids``) are
    native, but the centroids never move - the root cause of drift effects.
    """

    nlist: int = 1024
    train_size: int | None = 100_000
    seed: int = 0
    kmeans_iters: int = 20
    name = "faiss-ivfflat"
    capabilities = Capabilities(True, True, True, True, "centroids frozen after training")

    def __post_init__(self) -> None:
        _check_metric(self.metric)
        if self.nlist < 1:
            raise ValueError("nlist must be >= 1")
        self._index = None

    def _make(self):
        quant = faiss.IndexFlatL2(self.dim)
        return faiss.IndexIVFFlat(quant, self.dim, self.nlist, faiss.METRIC_L2)

    def train(self, x):
        x = _prep(x, self.metric)
        if len(x) < self.nlist:
            raise ValueError(f"need at least nlist={self.nlist} training vectors, got {len(x)}")
        rng = np.random.default_rng(self.seed)
        if self.train_size is not None and len(x) > self.train_size:
            x = x[rng.choice(len(x), self.train_size, replace=False)]
        self._index = self._make()
        self._index.cp.seed = int(self.seed)
        self._index.cp.niter = int(self.kmeans_iters)
        self._index.cp.max_points_per_centroid = 10**9  # use the whole training sample
        self._index.train(x)

    def build(self, x, ids=None, train_on=None) -> float:
        """Train on ``train_on`` (default: ``x``) then add ``x``. Returns total time."""
        ids = np.arange(len(x), dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
        t0 = time.perf_counter()
        self.train(x if train_on is None else train_on)
        self._add(_prep(x, self.metric), ids)
        return time.perf_counter() - t0

    def _add(self, x, ids):
        self._index.add_with_ids(_prep(x, self.metric), ids)

    def _remove(self, ids):
        return int(self._index.remove_ids(ids))

    def _params(self, params):
        nprobe = int(params.get("nprobe", 8))
        if not 1 <= nprobe <= self.nlist:
            raise ValueError(f"nprobe must be in [1, {self.nlist}]")
        return faiss.SearchParametersIVF(nprobe=nprobe)

    def _search_batch(self, q, k, params):
        sp = self._params(params)
        faiss.cvar.indexIVF_stats.reset()
        D, I = self._index.search(_prep(q, self.metric), k, params=sp)
        # +nlist: the coarse quantiser compares the query with every centroid
        nd = float(faiss.cvar.indexIVF_stats.ndis) + self.nlist * len(q)
        return _post(D, self.metric), I, nd

    # ---- introspection used by the drift experiments and the certificate
    @property
    def centroids(self) -> np.ndarray:
        return self._index.quantizer.reconstruct_n(0, self.nlist)

    def list_sizes(self) -> np.ndarray:
        inv = self._index.invlists
        return np.array([inv.list_size(i) for i in range(self.nlist)], dtype=np.int64)

    @property
    def ntotal(self):
        return 0 if self._index is None else int(self._index.ntotal)

    def memory_bytes(self):
        return int(faiss.serialize_index(self._index).nbytes)

    def describe(self):
        return {**super().describe(), "nlist": self.nlist}


@dataclass
class FaissIVFPQ(FaissIVFFlat):
    """IVF with product-quantised residuals (Jegou et al., 2011).

    ``m`` sub-quantisers of ``nbits`` bits each -> ``m * nbits / 8`` bytes per
    vector. Reported distances are *approximate* (asymmetric distance
    computation); recall is always evaluated on ids, and tail analyses re-score
    returned ids with exact distances. Optional exact re-ranking of the top
    ``k * refine`` PQ candidates (``refine > 1``) stores the raw vectors too.
    """

    m: int = 16
    nbits: int = 8
    refine: int = 1
    name = "faiss-ivfpq"
    capabilities = Capabilities(True, True, True, False, "PQ distances are approximate")

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dim % self.m != 0:
            raise ValueError(f"dim={self.dim} must be divisible by m={self.m}")
        if self.refine < 1:
            raise ValueError("refine must be >= 1")

    def _make(self):
        quant = faiss.IndexFlatL2(self.dim)
        return faiss.IndexIVFPQ(quant, self.dim, self.nlist, self.m, self.nbits)

    def train(self, x):
        super().train(x)
        if self.refine > 1:
            self._ivf = self._index
            self._index = faiss.IndexRefineFlat(self._ivf)

    @property
    def _ivf_index(self):
        return self._ivf if self.refine > 1 else self._index

    def _search_batch(self, q, k, params):
        nprobe = int(params.get("nprobe", 8))
        if not 1 <= nprobe <= self.nlist:
            raise ValueError(f"nprobe must be in [1, {self.nlist}]")
        faiss.cvar.indexIVF_stats.reset()
        if self.refine > 1:
            sp = faiss.IndexRefineSearchParameters(
                k_factor=float(self.refine), base_index_params=faiss.SearchParametersIVF(nprobe=nprobe)
            )
            D, I = self._index.search(_prep(q, self.metric), k, params=sp)
            extra = k * self.refine * len(q)
        else:
            D, I = self._index.search(_prep(q, self.metric), k, params=faiss.SearchParametersIVF(nprobe=nprobe))
            extra = 0
        nd = float(faiss.cvar.indexIVF_stats.ndis) + self.nlist * len(q) + extra
        return _post(D, self.metric), I, nd

    @property
    def centroids(self):
        return self._ivf_index.quantizer.reconstruct_n(0, self.nlist)

    def list_sizes(self):
        inv = self._ivf_index.invlists
        return np.array([inv.list_size(i) for i in range(self.nlist)], dtype=np.int64)

    def _add(self, x, ids):
        if self.refine > 1:
            if not np.array_equal(ids, np.arange(self.ntotal, self.ntotal + len(ids))):
                raise NotImplementedError("IVF-PQ with refine>1 only supports sequential ids")
            self._index.add(_prep(x, self.metric))
        else:
            super()._add(x, ids)

    def _remove(self, ids):
        if self.refine > 1:
            raise NotImplementedError("remove with refine>1 not supported by IndexRefineFlat")
        return super()._remove(ids)

    def describe(self):
        return {**super().describe(), "m": self.m, "nbits": self.nbits, "refine": self.refine}
