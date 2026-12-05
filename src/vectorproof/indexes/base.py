"""Common interface for approximate (and exact reference) indexes.

Every backend reports, per search, not only (distances, ids) but also a
*cost*: the number of distance computations performed. Distance computations
are the dominant, hardware-independent unit of work in both graph and IVF
search, so budget-matched comparisons (Section "adaptive search") use them
instead of, or in addition to, wall-clock latency.

Update semantics are declared explicitly through :class:`Capabilities`. The
dynamic-workload simulator refuses to call an operation a backend does not
support natively; rebuilding is always an *explicit, separately labelled*
operation, never a silent substitute.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np


class UnsupportedOperation(RuntimeError):
    """Raised when a backend is asked for an update it does not support natively."""


@dataclass(frozen=True)
class Capabilities:
    incremental_insert: bool
    native_delete: bool
    requires_training: bool
    exact_distances: bool  # are reported distances exact (False for PQ)?
    notes: str = ""


@dataclass
class SearchResult:
    distances: np.ndarray  # (nq, k) as reported by the backend
    ids: np.ndarray  # (nq, k) external ids, -1 if fewer than k results
    ndis: np.ndarray  # (nq,) distance computations per query (or batch mean broadcast)
    seconds: np.ndarray  # (nq,) wall time per query (per-query mode) or batch mean
    per_query: bool  # True if ndis/seconds were measured query-by-query


@dataclass
class ANNIndex(ABC):
    """Abstract base. Subclasses set ``name`` and ``capabilities``."""

    dim: int
    metric: str = "l2"

    name: ClassVar[str] = "abstract"
    capabilities: ClassVar[Capabilities] = Capabilities(False, False, False, True)

    # ------------------------------------------------------------------ build
    @abstractmethod
    def build(self, x: np.ndarray, ids: np.ndarray | None = None) -> float:
        """(Re)build from scratch; returns build time in seconds."""

    def add(self, x: np.ndarray, ids: np.ndarray) -> None:
        if not self.capabilities.incremental_insert:
            raise UnsupportedOperation(f"{self.name} does not support incremental insertion")
        self._add(np.ascontiguousarray(x, dtype=np.float32), np.asarray(ids, dtype=np.int64))

    def remove(self, ids: np.ndarray) -> int:
        if not self.capabilities.native_delete:
            raise UnsupportedOperation(
                f"{self.name} has no native deletion; rebuild explicitly instead"
            )
        return self._remove(np.asarray(ids, dtype=np.int64))

    def _add(self, x: np.ndarray, ids: np.ndarray) -> None:  # pragma: no cover
        raise UnsupportedOperation

    def _remove(self, ids: np.ndarray) -> int:  # pragma: no cover
        raise UnsupportedOperation

    # ----------------------------------------------------------------- search
    @abstractmethod
    def _search_batch(self, q: np.ndarray, k: int, params: dict) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (D, I, total_ndis) for a batch."""

    def search(self, q: np.ndarray, k: int, per_query: bool = False, **params) -> SearchResult:
        """Search a batch of queries.

        ``per_query=True`` issues queries one at a time so that latency and
        distance-computation counts are measured per query (needed for tail
        latency and per-query cost). Thread count is controlled by the caller.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        q = np.ascontiguousarray(q, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (n, {self.dim})")
        if self.ntotal == 0:
            raise ValueError("cannot search an empty index")
        nq = q.shape[0]
        if not per_query:
            t0 = time.perf_counter()
            D, I, nd = self._search_batch(q, k, params)
            dt = time.perf_counter() - t0
            return SearchResult(D, I, np.full(nq, nd / max(nq, 1)), np.full(nq, dt / max(nq, 1)), False)
        D = np.empty((nq, k), dtype=np.float32)
        I = np.empty((nq, k), dtype=np.int64)
        nds = np.empty(nq)
        secs = np.empty(nq)
        for i in range(nq):
            t0 = time.perf_counter()
            d, ii, nd = self._search_batch(q[i : i + 1], k, params)
            secs[i] = time.perf_counter() - t0
            D[i], I[i], nds[i] = d[0], ii[0], nd
        return SearchResult(D, I, nds, secs, True)

    # ------------------------------------------------------------------- misc
    @property
    @abstractmethod
    def ntotal(self) -> int: ...

    @abstractmethod
    def memory_bytes(self) -> int:
        """Size of the serialised index (vectors + structure) in bytes."""

    def describe(self) -> dict:
        return {"index": self.name, "metric": self.metric, "dim": self.dim}
