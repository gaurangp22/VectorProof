import numpy as np
import pytest

from vectorproof.adaptive import (
    CertifiedIVF,
    LogisticRisk,
    auroc,
    build_trace,
    contrast,
    fixed,
    instability,
    matched_fixed,
    stability_doubling,
    threshold_for_rate,
    two_stage,
)
from vectorproof.datasets import clustered, gaussian
from vectorproof.exact import exact_knn
from vectorproof.indexes import make_index
from vectorproof.metrics import recall_per_query


@pytest.fixture(scope="module")
def setup():
    ds = gaussian(5000, 24, 200, seed=5)
    _, gt = exact_knn(ds.base, ds.queries, 10)
    ix = make_index("faiss-hnsw", 24, M=6, ef_construction=32)
    ix.build(ds.base)
    tr = build_trace(ix, ds.queries, gt, 10, [10, 20, 40, 80])
    return ds, gt, ix, tr


def test_trace_matches_online_execution(setup):
    ds, gt, ix, tr = setup
    online = ix.search(ds.queries, 10, per_query=True, ef_search=20)
    assert np.array_equal(online.ids, tr[20].ids)
    assert np.array_equal(online.ndis, tr[20].ndis)


def test_two_stage_extremes_equal_fixed(setup):
    *_, tr = setup
    n = len(tr[10].recall)
    none = two_stage(tr, 10, 80, np.zeros(n, bool))
    allq = two_stage(tr, 10, 80, np.ones(n, bool))
    assert np.array_equal(none.recall, fixed(tr, 10).recall)
    assert np.array_equal(allq.recall, fixed(tr, 80).recall)
    assert np.allclose(allq.ndis, tr[10].ndis + tr[80].ndis)  # restart is charged


def test_stability_doubling_cost_monotone_in_tau(setup):
    *_, tr = setup
    lo = stability_doubling(tr, 10, 80, 10, tau=0.5)
    hi = stability_doubling(tr, 10, 80, 10, tau=1.0)
    assert hi.ndis.mean() >= lo.ndis.mean()
    assert hi.recall.mean() >= lo.recall.mean() - 1e-12


def test_instability_and_contrast():
    a = np.array([[1, 2, 3, 4]])
    assert instability(a, a, 4)[0] == 0
    assert instability(a, np.array([[1, 2, 9, 8]]), 4)[0] == 0.5
    d = np.array([[1.0, 4.0, 4.0]])  # r = 1, 2, 2
    assert contrast(d, 3)[0] == pytest.approx(0.5)


def test_threshold_for_rate():
    s = np.arange(100.0)
    t = threshold_for_rate(s, 0.1)
    assert np.mean(s > t) == pytest.approx(0.1, abs=0.011)
    assert threshold_for_rate(s, 0) == np.inf


def test_auroc_and_logistic():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert auroc(np.array([1, 1, 1, 1.0]), np.array([0, 1, 0, 1])) == 0.5
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2))
    y = (X[:, 0] + 0.1 * rng.normal(size=2000)) > 0
    m = LogisticRisk().fit(X, y)
    assert auroc(m.score(X), y) > 0.95


def test_matched_fixed_interpolation():
    curve = [(100.0, {"m": 0.5}), (200.0, {"m": 0.7}), (400.0, {"m": 0.9})]
    r = matched_fixed(curve, 200.0, "m")
    assert r["interp"] == pytest.approx(0.7) and r["conservative"] == 0.7
    r = matched_fixed(curve, 250.0, "m")
    assert 0.7 < r["interp"] < 0.9 and r["conservative"] == 0.9


# ------------------------------------------------------------- IVF certificate
@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_certified_queries_are_exact(metric):
    """The bisector certificate is a theorem: every certified query must have
    recall 1 against the independent ground truth."""
    ds = gaussian(6000, 16, 150, seed=9)
    _, gt = exact_knn(ds.base, ds.queries, 10, metric=metric)
    ivf = make_index("faiss-ivfflat", 16, metric=metric, nlist=64, seed=0)
    ivf.build(ds.base)
    res = CertifiedIVF(ivf).search(ds.queries, 10, nprobe_max=64)
    rec = recall_per_query(res.ids, gt)
    assert res.certified.any()
    assert rec[res.certified].min() == 1.0
    # probing all cells is always exact and always certified
    full = CertifiedIVF(ivf).search(ds.queries[:20], 10, nprobe_start=64)
    assert full.certified.all() and recall_per_query(full.ids, gt[:20]).min() == 1.0


def test_certificate_cost_equals_single_scan_of_final_cells():
    ds = clustered(5000, 16, 30, n_clusters=8, seed=2)
    ivf = make_index("faiss-ivfflat", 16, nlist=32, seed=0)
    ivf.build(ds.base)
    res = CertifiedIVF(ivf).search(ds.queries, 10)
    for i in range(5):
        p = int(res.nprobe_used[i])
        r = ivf.search(ds.queries[i : i + 1], 10, nprobe=p)
        assert res.ndis[i] == pytest.approx(r.ndis[0])


def test_relaxed_alpha_is_cheaper():
    ds = gaussian(6000, 16, 100, seed=1)
    ivf = make_index("faiss-ivfflat", 16, nlist=64, seed=0)
    ivf.build(ds.base)
    c = CertifiedIVF(ivf)
    a1 = c.search(ds.queries, 10, alpha=1.0)
    a5 = c.search(ds.queries, 10, alpha=0.5)
    assert a5.ndis.mean() <= a1.ndis.mean()
    with pytest.raises(ValueError):
        c.search(ds.queries, 10, alpha=1.5)


def test_certificate_rejects_pq():
    ds = gaussian(2000, 16, 5, seed=0)
    pq = make_index("faiss-ivfpq", 16, nlist=16, m=4)
    pq.build(ds.base)
    with pytest.raises(TypeError):
        CertifiedIVF(pq)
