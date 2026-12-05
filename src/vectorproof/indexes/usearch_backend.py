"""usearch HNSW backend (Vardanian, unum-cloud/usearch).

Included as a second, independent HNSW implementation and because, unlike
FAISS HNSW, it supports **native deletion** (``Index.remove``). We originally
planned to use hnswlib for this role, but hnswlib 0.8.0 has no pre-built wheel
for Python 3.14 on Windows and could not be compiled without a C++ toolchain on
the experiment machine (see docs/RESEARCH_LOG.md). The ``HnswlibHNSW`` adapter
below is provided and used automatically if hnswlib is importable.

usearch reports per-search ``computed_distances``, which we use as the cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from vectorproof.exact import normalize_rows
from vectorproof.indexes.base import ANNIndex, Capabilities

try:  # pragma: no cover - availability depends on the platform
    from usearch.index import Index as _UIndex

    HAVE_USEARCH = True
except Exception:  # pragma: no cover
    HAVE_USEARCH = False

try:  # pragma: no cover
    import hnswlib  # type: ignore

    HAVE_HNSWLIB = True
except Exception:  # pragma: no cover
    HAVE_HNSWLIB = False


@dataclass
class UsearchHNSW(ANNIndex):
    M: int = 16
    ef_construction: int = 200
    threads: int = 0  # 0 = all cores for construction
    name = "usearch-hnsw"
    capabilities = Capabilities(True, True, False, True, "native remove(); slots may be reused")

    def __post_init__(self) -> None:
        if not HAVE_USEARCH:
            raise ImportError("usearch is not installed")
        if self.metric not in ("l2", "cosine"):
            raise ValueError(f"unknown metric {self.metric!r}")
        self._new()

    def _new(self):
        self._index = _UIndex(
            ndim=self.dim,
            metric="l2sq",  # cosine handled via normalisation, as for FAISS
            dtype="f32",
            connectivity=self.M,
            expansion_add=self.ef_construction,
            expansion_search=64,
        )

    def _prep(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        return normalize_rows(x) if self.metric == "cosine" else x

    def build(self, x, ids=None) -> float:
        self._new()
        ids = np.arange(len(x), dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
        t0 = time.perf_counter()
        self._add(self._prep(x), ids)
        return time.perf_counter() - t0

    def _add(self, x, ids):
        self._index.add(ids.astype(np.uint64), self._prep(x), threads=self.threads)

    def _remove(self, ids):
        return int(self._index.remove(ids.astype(np.uint64)))

    def _search_batch(self, q, k, params):
        ef = int(params.get("ef_search", 64))
        if ef < 1:
            raise ValueError("ef_search must be >= 1")
        self._index.expansion_search = ef
        r = self._index.search(self._prep(q), k, threads=int(params.get("threads", 1)))
        if hasattr(r, "counts"):  # BatchMatches
            keys = np.asarray(r.keys, dtype=np.int64).reshape(len(q), -1)
            dist = np.asarray(r.distances, dtype=np.float32).reshape(len(q), -1)
            counts = np.asarray(r.counts).reshape(-1)
        else:  # a single query returns ``Matches`` with only the found results
            keys = np.asarray(r.keys, dtype=np.int64).reshape(1, -1)
            dist = np.asarray(r.distances, dtype=np.float32).reshape(1, -1)
            counts = np.array([keys.shape[1]])
        # pad missing results with -1 / inf
        for i, c in enumerate(counts):
            if c < keys.shape[1]:
                keys[i, c:] = -1
                dist[i, c:] = np.inf
        if keys.shape[1] < k:
            pad = k - keys.shape[1]
            keys = np.pad(keys, ((0, 0), (0, pad)), constant_values=-1)
            dist = np.pad(dist, ((0, 0), (0, pad)), constant_values=np.inf)
        if self.metric == "cosine":
            dist = dist / 2.0
        return dist, keys, float(r.computed_distances)

    @property
    def ntotal(self):
        return int(len(self._index))

    def memory_bytes(self):
        return int(self._index.serialized_length)

    def describe(self):
        return {**super().describe(), "M": self.M, "ef_construction": self.ef_construction}


@dataclass
class HnswlibHNSW(ANNIndex):  # pragma: no cover - only used when hnswlib is importable
    M: int = 16
    ef_construction: int = 200
    max_elements: int = 2_000_000
    name = "hnswlib"
    capabilities = Capabilities(True, True, False, True, "mark_deleted (logical deletion)")

    def __post_init__(self):
        if not HAVE_HNSWLIB:
            raise ImportError("hnswlib is not installed")
        self._new()

    def _new(self):
        self._index = hnswlib.Index(space="l2" if self.metric == "l2" else "cosine", dim=self.dim)
        self._index.init_index(max_elements=self.max_elements, ef_construction=self.ef_construction, M=self.M)

    def build(self, x, ids=None):
        self._new()
        ids = np.arange(len(x)) if ids is None else ids
        t0 = time.perf_counter()
        self._index.add_items(x, ids)
        return time.perf_counter() - t0

    def _add(self, x, ids):
        self._index.add_items(x, ids)

    def _remove(self, ids):
        for i in ids:
            self._index.mark_deleted(int(i))
        return len(ids)

    def _search_batch(self, q, k, params):
        self._index.set_ef(int(params.get("ef_search", 64)))
        I, D = self._index.knn_query(q, k=k)
        return D, I.astype(np.int64), float("nan")

    @property
    def ntotal(self):
        return int(self._index.get_current_count())

    def memory_bytes(self):
        return -1
