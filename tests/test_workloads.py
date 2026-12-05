import numpy as np
import pytest

from vectorproof.datasets import gaussian
from vectorproof.indexes import UnsupportedOperation, make_index
from vectorproof.workloads import LiveSet, Op, run_workload, self_reachability


def test_liveset():
    s = LiveSet(2)
    s.insert(np.array([1, 2]), np.ones((2, 2)))
    with pytest.raises(ValueError):
        s.insert(np.array([1]), np.ones((1, 2)))
    s.delete(np.array([1]))
    x, ids = s.arrays()
    assert ids.tolist() == [2] and len(s) == 1


def test_workload_ground_truth_tracks_live_set():
    ds = gaussian(3000, 8, 50, seed=0)
    ix = make_index("faiss-flat", 8)
    ix.build(np.empty((0, 8), np.float32))
    ops = [
        Op("insert", ds.base[:1000], np.arange(1000)),
        Op("evaluate", queries=ds.queries, label="a"),
        Op("delete", ids=np.arange(0, 1000, 2)),
        Op("insert", ds.base[1000:2000], np.arange(1000, 2000)),
        Op("evaluate", queries=ds.queries, label="b"),
    ]
    rows = run_workload(ix, ops)
    assert [r["n_live"] for r in rows] == [1000, 1500]
    assert all(r["recall_mean"] == 1.0 for r in rows)  # exact index stays exact


def test_unsupported_delete_is_not_silently_rebuilt():
    ds = gaussian(500, 8, 5, seed=0)
    ix = make_index("faiss-hnsw", 8)
    ix.build(ds.base, np.arange(500))
    with pytest.raises(UnsupportedOperation):
        run_workload(ix, [Op("delete", ids=np.arange(10))])


def test_explicit_rebuild_is_recorded():
    ds = gaussian(800, 8, 20, seed=0)
    ix = make_index("faiss-hnsw", 8)
    ix.build(np.empty((0, 8), np.float32))
    rows = run_workload(
        ix,
        [Op("insert", ds.base, np.arange(800)), Op("rebuild"), Op("evaluate", queries=ds.queries)],
        search_params={"ef_search": 64},
    )
    assert rows[0]["t_rebuild_s"] > 0 and rows[0]["index_ntotal"] == 800


def test_self_reachability_of_exact_index_is_one():
    ds = gaussian(500, 8, 5, seed=0)
    ix = make_index("faiss-flat", 8)
    ix.build(ds.base)
    assert self_reachability(ix, ds.base, np.arange(500), sample=200) == 1.0
