"""Integration tests for every backend against the independent NumPy ground truth."""

import numpy as np
import pytest

from vectorproof.datasets import clustered
from vectorproof.exact import exact_knn
from vectorproof.indexes import REGISTRY, UnsupportedOperation, capability_table, make_index
from vectorproof.metrics import recall_per_query

D = 32
PARAMS = {
    "faiss-flat": ({}, {}),
    "faiss-hnsw": ({"M": 16, "ef_construction": 100}, {"ef_search": 128}),
    "usearch-hnsw": ({"M": 16, "ef_construction": 100}, {"ef_search": 128}),
    "faiss-ivfflat": ({"nlist": 32}, {"nprobe": 32}),
    "faiss-ivfpq": ({"nlist": 32, "m": 8, "refine": 8}, {"nprobe": 32}),
}


@pytest.fixture(scope="module")
def data():
    ds = clustered(4000, D, 100, n_clusters=16, seed=11)
    _, gt = exact_knn(ds.base, ds.queries, 10)
    return ds, gt


@pytest.mark.parametrize("kind", sorted(PARAMS))
@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_backend_high_budget_recall(kind, metric, data):
    ds, _ = data
    _, gt = exact_knn(ds.base, ds.queries, 10, metric=metric)
    bp, sp = PARAMS[kind]
    ix = make_index(kind, D, metric=metric, **bp)
    ix.build(ds.base)
    assert ix.ntotal == len(ds.base)
    r = ix.search(ds.queries, 10, **sp)
    rec = recall_per_query(r.ids, gt).mean()
    floor = 1.0 if kind in ("faiss-flat", "faiss-ivfflat") else 0.95
    assert rec >= floor - 1e-9, f"{kind}/{metric}: recall {rec}"
    assert (r.ndis > 0).all()
    assert ix.memory_bytes() > 0


def test_flat_reference_agrees_with_numpy_exactly(data):
    ds, gt = data
    ix = make_index("faiss-flat", D)
    ix.build(ds.base)
    r = ix.search(ds.queries, 10)
    assert recall_per_query(r.ids, gt).min() == 1.0


@pytest.mark.parametrize("kind", ["faiss-hnsw", "faiss-ivfflat", "usearch-hnsw"])
def test_per_query_mode_equals_batch_mode(kind, data):
    ds, _ = data
    bp, _ = PARAMS[kind]
    sp = {"ef_search": 32} if "hnsw" in kind else {"nprobe": 4}
    ix = make_index(kind, D, **bp)
    ix.build(ds.base)
    a = ix.search(ds.queries, 10, **sp)
    b = ix.search(ds.queries, 10, per_query=True, **sp)
    assert np.mean(a.ids == b.ids) > 0.99
    assert b.per_query and (b.seconds > 0).all()


def test_hnsw_search_is_deterministic_and_candidate_prefix_property(data):
    """Trace-based policy evaluation relies on (a) determinism and (b) top-k of a
    k_out=ef search being the same as a k-search at the same ef (FAISS uses
    ef = max(efSearch, k))."""
    ds, _ = data
    ix = make_index("faiss-hnsw", D, M=8, ef_construction=40)
    ix.build(ds.base)
    a = ix.search(ds.queries, 10, ef_search=24)
    b = ix.search(ds.queries, 10, ef_search=24)
    c = ix.search(ds.queries, 24, ef_search=24)
    assert np.array_equal(a.ids, b.ids)
    assert np.array_equal(a.ids, c.ids[:, :10])
    assert np.array_equal(a.ndis, c.ndis)


def test_recall_increases_with_budget(data):
    ds, gt = data
    ix = make_index("faiss-hnsw", D, M=4, ef_construction=16)
    ix.build(ds.base)
    recs = [recall_per_query(ix.search(ds.queries, 10, ef_search=ef).ids, gt).mean() for ef in (10, 40, 200)]
    assert recs[0] <= recs[1] + 0.01 <= recs[2] + 0.02


def test_capabilities_are_enforced(data):
    ds, _ = data
    ix = make_index("faiss-hnsw", D)
    ix.build(ds.base[:100])
    with pytest.raises(UnsupportedOperation):
        ix.remove(np.array([1]))
    names = {r["backend"]: r for r in capability_table()}
    assert names["faiss-hnsw"]["native_delete"] is False
    assert names["faiss-ivfflat"]["native_delete"] is True
    assert names["usearch-hnsw"]["native_delete"] is True


@pytest.mark.parametrize("kind", ["faiss-ivfflat", "usearch-hnsw", "faiss-flat"])
def test_native_delete_removes_from_results(kind, data):
    ds, _ = data
    bp, sp = PARAMS[kind]
    ix = make_index(kind, D, **bp)
    ix.build(ds.base)
    gone = exact_knn(ds.base, ds.queries[:5], 1)[1][:, 0]
    assert ix.remove(gone) == len(np.unique(gone))
    r = ix.search(ds.queries[:5], 10, **sp)
    assert not np.isin(gone, r.ids).any()


def test_insert_with_external_ids(data):
    ds, _ = data
    ix = make_index("faiss-hnsw", D)
    ix.build(ds.base[:2000], ids=np.arange(2000) + 10_000)
    ix.add(ds.base[2000:2100], ids=np.arange(100) + 50_000)
    r = ix.search(ds.base[2050:2051], 1, ef_search=64)
    assert r.ids[0, 0] == 50_050


def test_invalid_parameters():
    with pytest.raises(ValueError):
        make_index("nope", 4)
    with pytest.raises(ValueError):
        make_index("faiss-hnsw", 4, M=1)
    with pytest.raises(ValueError):
        make_index("faiss-ivfpq", 30, m=8)  # 30 not divisible by 8
    ix = make_index("faiss-ivfflat", 4, nlist=8)
    with pytest.raises(ValueError):
        ix.build(np.random.rand(5, 4).astype(np.float32))  # fewer points than nlist
    ix.build(np.random.rand(100, 4).astype(np.float32))
    with pytest.raises(ValueError):
        ix.search(np.random.rand(1, 4), 1, nprobe=9)
    with pytest.raises(ValueError):
        ix.search(np.random.rand(1, 3), 1)
    h = make_index("faiss-hnsw", 4)
    with pytest.raises(ValueError):
        h.search(np.random.rand(1, 4), 1)  # empty index


def test_ivf_reproducible_with_seed(data):
    ds, _ = data
    a = make_index("faiss-ivfflat", D, nlist=32, seed=3)
    b = make_index("faiss-ivfflat", D, nlist=32, seed=3)
    a.build(ds.base)
    b.build(ds.base)
    assert np.allclose(a.centroids, b.centroids)
    assert np.array_equal(a.search(ds.queries, 10, nprobe=2).ids, b.search(ds.queries, 10, nprobe=2).ids)


def test_registry_complete():
    assert {"faiss-flat", "faiss-hnsw", "faiss-ivfflat", "faiss-ivfpq", "usearch-hnsw"} <= set(REGISTRY)
