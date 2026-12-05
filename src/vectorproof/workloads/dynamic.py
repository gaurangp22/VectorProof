"""Controlled dynamic-workload simulator.

A workload is a list of :class:`Op` steps (insert / delete / rebuild /
evaluate) applied to one live index and, in lock-step, to an exact *mirror* of
the live set (a dict id -> vector). Ground truth at each evaluation point is
recomputed from the mirror with the NumPy exact engine, so it is independent of
the index under test.

Unsupported operations raise :class:`UnsupportedOperation`; a rebuild happens
only when the workload contains an explicit ``rebuild`` step, and the results
table labels it as such. This prevents the common benchmarking error of
reporting "deletion support" for a backend that silently rebuilt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from vectorproof.exact import ExactSearch
from vectorproof.indexes.base import ANNIndex, UnsupportedOperation
from vectorproof.metrics.recall import recall_per_query, summarize


@dataclass
class Op:
    kind: Literal["insert", "delete", "rebuild", "evaluate"]
    vectors: np.ndarray | None = None
    ids: np.ndarray | None = None
    queries: np.ndarray | None = None
    label: str = ""


@dataclass
class LiveSet:
    dim: int
    _vecs: dict = field(default_factory=dict)

    def insert(self, ids, x):
        for i, v in zip(ids.tolist(), x):
            if i in self._vecs:
                raise ValueError(f"duplicate id {i}")
            self._vecs[i] = v

    def delete(self, ids):
        for i in ids.tolist():
            del self._vecs[i]

    def arrays(self):
        if not self._vecs:
            return np.empty((0, self.dim), np.float32), np.empty(0, np.int64)
        ids = np.fromiter(self._vecs.keys(), np.int64, len(self._vecs))
        return np.stack(list(self._vecs.values())).astype(np.float32), ids

    def __len__(self):
        return len(self._vecs)


def run_workload(
    index: ANNIndex,
    ops: list[Op],
    k: int = 10,
    search_params: dict | None = None,
    rebuild_fn: Callable[[ANNIndex, np.ndarray, np.ndarray], float] | None = None,
    extra_eval: Callable[[ANNIndex, np.ndarray, np.ndarray], dict] | None = None,
) -> list[dict]:
    """Apply ``ops`` and return one row per ``evaluate`` step."""
    live = LiveSet(index.dim)
    rows = []
    step = 0
    t_ins = t_del = t_reb = 0.0
    search_params = search_params or {}
    for op in ops:
        if op.kind == "insert":
            t0 = time.perf_counter()
            if index.ntotal == 0 and index.capabilities.requires_training:
                raise UnsupportedOperation("train the index (build) before inserting")
            index.add(op.vectors, op.ids)
            t_ins += time.perf_counter() - t0
            live.insert(op.ids, op.vectors)
        elif op.kind == "delete":
            t0 = time.perf_counter()
            index.remove(op.ids)  # raises if not native
            t_del += time.perf_counter() - t0
            live.delete(op.ids)
        elif op.kind == "rebuild":
            x, ids = live.arrays()
            t_reb += rebuild_fn(index, x, ids) if rebuild_fn else index.build(x, ids)
        elif op.kind == "evaluate":
            x, ids = live.arrays()
            _, pos = ExactSearch(x, metric=index.metric).search(op.queries, k)
            true_ids = ids[pos]
            res = index.search(op.queries, k, **search_params)
            rec = recall_per_query(res.ids, true_ids, k)
            row = {
                "step": step, "label": op.label, "n_live": len(live), "index_ntotal": index.ntotal,
                **summarize(rec, "recall_"), "mean_ndis": float(res.ndis.mean()),
                "t_insert_s": t_ins, "t_delete_s": t_del, "t_rebuild_s": t_reb,
                "memory_bytes": index.memory_bytes(),
            }
            if extra_eval:
                row.update(extra_eval(index, x, ids))
            rows.append(row)
            step += 1
        else:
            raise ValueError(f"unknown op {op.kind!r}")
    return rows


def self_reachability(index: ANNIndex, x: np.ndarray, ids: np.ndarray, sample: int = 2000,
                      seed: int = 0, **params) -> float:
    """Fraction of sampled live points returned at rank 1 when queried with
    their own vector. A point that cannot find itself is effectively
    *unreachable* by greedy search (cf. Xiao et al., 2024)."""
    if len(x) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(x), min(sample, len(x)), replace=False)
    res = index.search(x[sel], 1, **params)
    return float(np.mean(res.ids[:, 0] == ids[sel]))
