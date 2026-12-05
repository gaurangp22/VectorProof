"""Resumable best-first search over a FAISS HNSW graph.

Motivation
----------
Restart-based escalation (``policies.two_stage``) pays the stage-0 search twice
for every escalated query, and MATH.md §9 shows this structurally favours
fixed-budget search. FAISS exposes the graph but not a resumable search loop,
so this module re-implements HNSW search in NumPy/Python on the *same graph*
(read from ``faiss.IndexHNSW.hnsw``) with explicit, persistent search state:

* ``C``         - min-heap of candidates still to expand,
* ``W``         - the best-``ef`` results seen so far,
* ``pool``      - every visited-but-not-kept (distance, node) pair,
* ``visited`` / ``expanded`` - node sets.

``state.run(ef)`` executes the standard HNSW layer-0 loop (expand the closest
candidate until it is farther than the worst of ``ef`` results). Calling it
again with a larger ef *resumes*: points previously discarded only because W
was full are re-admitted from the pool, unexpanded members of the enlarged W
re-enter C, and the loop continues. No distance is ever computed twice, so
the cost of ``run(ef0); run(ef1)`` is the cost of the work actually done.

This is a reference implementation for *counting work*. It is far slower in
wall-clock than FAISS's C++ loop, so only distance computations are compared,
and fixed-budget baselines are run with this same implementation for a fair
comparison. ``tests/test_resumable.py`` checks that it matches FAISS's recall
and cost closely at equal ef.
"""

from __future__ import annotations

import heapq

import faiss
import numpy as np


class HNSWGraph:
    def __init__(self, faiss_hnsw_wrapper):
        """``faiss_hnsw_wrapper``: a :class:`vectorproof.indexes.FaissHNSW` (metric l2)."""
        ix = faiss_hnsw_wrapper._index
        h = ix.hnsw
        self.ext_ids = faiss_hnsw_wrapper._ids
        self.metric = faiss_hnsw_wrapper.metric
        self.nb = faiss.vector_to_array(h.neighbors).astype(np.int64)
        self.off = faiss.vector_to_array(h.offsets).astype(np.int64)
        self.cum = faiss.vector_to_array(h.cum_nneighbor_per_level).astype(np.int64)
        self.levels = faiss.vector_to_array(h.levels).astype(np.int64)  # = top level + 1
        self.entry = int(h.entry_point)
        self.max_level = int(h.max_level)
        self.x = ix.storage.reconstruct_n(0, ix.ntotal).astype(np.float32)

    def neighbors(self, i: int, level: int) -> np.ndarray:
        s = self.off[i] + self.cum[level]
        e = self.off[i] + self.cum[level + 1]
        r = self.nb[s:e]
        return r[r >= 0]

    def _d(self, q, ids):
        diff = self.x[ids] - q
        return np.einsum("ij,ij->i", diff, diff)

    def start(self, q: np.ndarray) -> "SearchState":
        """Greedy descent through the upper layers, then an initialised layer-0 state."""
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        if self.metric == "cosine":
            q = q / max(np.linalg.norm(q), 1e-12)
        cur = self.entry
        dcur = float(self._d(q, np.array([cur]))[0])
        ndis = 1
        for level in range(self.max_level, 0, -1):
            improved = True
            while improved:
                improved = False
                nbrs = self.neighbors(cur, level)
                if nbrs.size == 0:
                    break
                d = self._d(q, nbrs)
                ndis += nbrs.size
                j = int(np.argmin(d))
                if d[j] < dcur:
                    cur, dcur, improved = int(nbrs[j]), float(d[j]), True
        return SearchState(self, q, cur, dcur, ndis)


class SearchState:
    def __init__(self, g: HNSWGraph, q, entry, dentry, ndis):
        self.g, self.q = g, q
        self.ndis = ndis
        self.visited = {entry}
        self.expanded: set[int] = set()
        self.C = [(dentry, entry)]
        self.W = [(-dentry, entry)]  # max-heap via negation
        self.pool: list[tuple[float, int]] = []
        self.ef = 0
        self.order: list[tuple[float, int]] = []  # (distance, node) of each expansion, in order

    def _readmit(self, ef):
        """Enlarge W to the best ``ef`` of everything visited so far."""
        if not self.pool:
            return
        allw = [(-d, i) for d, i in self.W] + self.pool
        allw.sort()
        keep, self.pool = allw[:ef], allw[ef:]
        self.W = [(-d, i) for d, i in keep]
        heapq.heapify(self.W)
        inC = {i for _, i in self.C}
        for d, i in keep:
            if i not in self.expanded and i not in inC:
                heapq.heappush(self.C, (d, i))

    def run(self, ef: int) -> "SearchState":
        if ef < self.ef:
            raise ValueError("ef can only grow when resuming")
        self._readmit(ef)
        self.ef = ef
        g, q = self.g, self.q
        C, W, pool, visited = self.C, self.W, self.pool, self.visited
        while C:
            d, c = C[0]
            if len(W) >= ef and d > -W[0][0]:
                break
            heapq.heappop(C)
            if c in self.expanded:
                continue
            self.expanded.add(c)
            self.order.append((d, c))
            nbrs = [n for n in g.neighbors(c, 0).tolist() if n not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            ds = g._d(q, np.asarray(nbrs))
            self.ndis += len(nbrs)
            for dn, n in zip(ds.tolist(), nbrs):
                if len(W) < ef or dn < -W[0][0]:
                    heapq.heappush(C, (dn, n))
                    heapq.heappush(W, (-dn, n))
                    if len(W) > ef:
                        nd, ni = heapq.heappop(W)
                        pool.append((-nd, ni))
                else:
                    pool.append((dn, n))
        return self

    def topk(self, k: int):
        best = sorted((-d, i) for d, i in self.W)[:k]
        d = np.full(k, np.inf)
        i = np.full(k, -1, np.int64)
        for j, (dd, ii) in enumerate(best):
            d[j], i[j] = dd, self.g.ext_ids[ii]
        return d, i

    def candidate_dists(self) -> np.ndarray:
        """Sorted distances of the current W (the free candidate list used by signals)."""
        return np.sort(np.array([-d for d, _ in self.W]))


def search(graph: HNSWGraph, queries, k: int, ef: int):
    """Fixed-ef search with the reference loop. Returns (D, I, ndis)."""
    nq = len(queries)
    D = np.empty((nq, k))
    I = np.empty((nq, k), np.int64)
    nd = np.empty(nq)
    for t in range(nq):
        s = graph.start(queries[t]).run(max(ef, k))
        D[t], I[t] = s.topk(k)
        nd[t] = s.ndis
    return D, I, nd
