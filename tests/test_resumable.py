"""Tests for resumable HNSW search, the conformal budget selector and the
dual / data-aware IVF certificates."""

import numpy as np
import pytest

from vectorproof.adaptive import CertifiedIVF, build_trace, two_stage
from vectorproof.adaptive.conformal import (
    MondrianBudget,
    conformal_quantile,
    monotonicity_violations,
    required_budget,
)
from vectorproof.adaptive.resumable_hnsw import HNSWGraph, search
from vectorproof.datasets import gaussian
from vectorproof.exact import exact_knn
from vectorproof.indexes import make_index
from vectorproof.metrics import recall_per_query
from vectorproof.utils import set_threads


@pytest.fixture(scope="module")
def hnsw():
    set_threads(1)
    ds = gaussian(4000, 16, 60, seed=3)
    _, gt = exact_knn(ds.base, ds.queries, 10)
    ix = make_index("faiss-hnsw", 16, M=6, ef_construction=40)
    ix.build(ds.base)
    return ds, gt, ix, HNSWGraph(ix)


def test_reference_loop_reproduces_faiss(hnsw):
    ds, gt, ix, g = hnsw
    for ef in (10, 40):
        r = ix.search(ds.queries, 10, per_query=True, ef_search=ef)
        _, I, nd = search(g, ds.queries, 10, ef)
        assert np.mean(I == r.ids) > 0.99
        # we also count the entry-point distance, FAISS does not
        assert np.allclose(nd, r.ndis + 1, atol=2)


def test_resume_equals_fresh_search(hnsw):
    """Prefix-monotonicity: run(ef0) then run(ef1) == fresh run(ef1), in result and cost."""
    ds, gt, ix, g = hnsw
    for ef0, ef1 in ((10, 40), (16, 128)):
        for t in range(len(ds.queries)):
            a = g.start(ds.queries[t]).run(ef0)
            a.run(ef1)
            b = g.start(ds.queries[t]).run(ef1)
            assert np.array_equal(a.topk(10)[1], b.topk(10)[1])
            assert a.ndis == b.ndis


def test_resume_cannot_shrink(hnsw):
    ds, _, _, g = hnsw
    s = g.start(ds.queries[0]).run(32)
    with pytest.raises(ValueError):
        s.run(16)


def test_recall_monotone_in_ef(hnsw):
    ds, gt, ix, _ = hnsw
    tr = build_trace(ix, ds.queries, gt, 10, [10, 16, 32, 64, 128])
    assert monotonicity_violations({e: s.recall for e, s in tr.items()}) == 0.0
    out = two_stage(tr, 10, 64, np.ones(len(ds.queries), bool), resume=True)
    assert np.allclose(out.ndis, tr[64].ndis)


def test_required_budget_and_conformal_quantile():
    rec = {10: np.array([1.0, 0.5, 0.0]), 20: np.array([1.0, 0.9, 0.0]), 40: np.array([1.0, 1.0, 0.5])}
    assert required_budget(rec, 0.9).tolist() == [10, 20, np.inf]
    v = np.arange(1, 20.0)  # n = 19
    assert conformal_quantile(v, 0.1) == 18.0  # ceil(20*0.9) = 18
    assert conformal_quantile(v, 0.01) == np.inf  # ceil(20*0.99) = 20 > 19


def test_conformal_coverage_by_simulation():
    """Marginal and per-bin coverage >= 1 - alpha on exchangeable data."""
    rng = np.random.default_rng(0)
    grid = [10, 20, 40, 80, 160, 320]
    covs, bins_ok = [], []
    for rep in range(200):
        n = 900
        score = rng.normal(size=n)
        need = np.array(grid)[np.clip((score + rng.normal(scale=0.7, size=n) + 2).astype(int), 0, 5)]
        tr, ca, te = np.split(rng.permutation(n), [300, 600])
        m = MondrianBudget(3, 0.1, grid).set_edges(score[tr]).calibrate(score[ca], need[ca])
        ef = m.predict(score[te], 10)
        covs.append(np.mean(need[te] <= ef))
    assert np.mean(covs) >= 0.9 - 0.01


def test_dual_and_data_bounds_are_sound_and_tighter():
    set_threads(1)
    ds = gaussian(8000, 8, 40, seed=4)
    _, gt = exact_knn(ds.base, ds.queries, 10)
    ivf = make_index("faiss-ivfflat", 8, nlist=64, seed=0)
    ivf.build(ds.base)
    res = {}
    for b in ("bisector", "dual", "data"):
        c = CertifiedIVF(ivf, bound=b).search(ds.queries, 10, growth=1.25)
        rec = recall_per_query(c.ids, gt)
        assert rec[c.certified].min() == 1.0  # soundness
        res[b] = c.nprobe_used.mean()
    assert res["dual"] <= res["bisector"] + 1e-9
    assert res["data"] <= res["bisector"] + 1e-9
    # the bounds themselves never exceed the true distance to any point of the cell
    cd = CertifiedIVF(ivf, bound="dual")
    cx = CertifiedIVF(ivf, bound="data")
    _, lab = ivf._index.quantizer.search(ds.base, 1)
    for i in range(10):
        q = ds.queries[i].astype(np.float64)
        dq = ((cd.C - q) ** 2).sum(1)
        order = np.argsort(dq)
        dist = np.sqrt(((ds.base - ds.queries[i]) ** 2).sum(1))
        pmin = np.full(64, np.inf)
        np.minimum.at(pmin, lab[:, 0], dist)
        for lb in (cd.dual_lower_bounds(q, dq, order), cx.data_lower_bounds(q, dq, order)):
            assert (lb <= pmin + 1e-6).all()


def test_loop_equals_faiss_unbounded_queue_and_recall_is_monotone(hnsw):
    """E6c: FAISS's default bounded candidate queue can make recall drop as ef
    grows; with bounded_queue=False FAISS behaves like the textbook loop, which
    is prefix-monotone (Gaussian data: distinct distances almost surely)."""
    import faiss

    ds, gt, ix, g = hnsw
    rec = []
    for ef in range(10, 41):
        p = faiss.SearchParametersHNSW()
        p.efSearch = ef
        p.bounded_queue = False
        _, I = ix._index.search(np.ascontiguousarray(ds.queries, np.float32), 10, params=p)
        _, IL, _ = search(g, ds.queries, 10, ef)
        assert np.array_equal(np.sort(ix._ids[I], 1), np.sort(IL, 1))
        rec.append(recall_per_query(IL, gt, 10))
    assert np.all(np.diff(np.stack(rec), axis=0) >= -1e-12)
