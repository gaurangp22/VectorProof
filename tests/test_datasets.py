import numpy as np
import pytest

from vectorproof.datasets import clustered, drifting_mixture, gaussian, make_dataset, sparse, uniform


@pytest.mark.parametrize("gen", [uniform, gaussian, clustered, sparse])
def test_shapes_dtype_and_reproducibility(gen):
    a = gen(300, 16, 20, seed=7)
    b = gen(300, 16, 20, seed=7)
    c = gen(300, 16, 20, seed=8)
    assert a.base.shape == (300, 16) and a.queries.shape == (20, 16)
    assert a.base.dtype == np.float32
    assert np.array_equal(a.base, b.base) and np.array_equal(a.queries, b.queries)
    assert not np.array_equal(a.base, c.base)


def test_base_independent_of_query_count():
    assert np.array_equal(gaussian(100, 4, 5, seed=1).base, gaussian(100, 4, 50, seed=1).base)


def test_query_modes_differ_in_distance_to_data():
    from vectorproof.exact import exact_knn

    d = {}
    for mode in ("in", "between", "far"):
        ds = clustered(3000, 16, 100, n_clusters=16, seed=0, query_mode=mode)
        d[mode] = np.median(exact_knn(ds.base, ds.queries, 1)[0])
    assert d["in"] < d["between"] < d["far"]


def test_sparse_density_and_no_empty_rows():
    ds = sparse(2000, 500, 10, density=0.02, seed=0)
    nnz = (ds.base != 0).mean()
    assert 0.015 < nnz < 0.025
    assert (np.abs(ds.base).sum(1) > 0).all()
    assert ds.metric == "cosine"


def test_drifting_mixture_moves():
    phases = drifting_mixture(3, 500, 8, 10, shift=1.0, seed=0)
    m = [p.base.mean(0) for p in phases]
    assert np.linalg.norm(m[2] - m[0]) > 0.5
    still = drifting_mixture(3, 500, 8, 10, shift=0.0, seed=0)
    assert np.allclose(still[0].meta["centres"], still[2].meta["centres"])


def test_invalid_params():
    with pytest.raises(ValueError):
        uniform(10, 0, 1)
    with pytest.raises(ValueError):
        sparse(10, 10, 1, density=0)
    with pytest.raises(ValueError):
        clustered(10, 4, 1, query_mode="nope")
    with pytest.raises(ValueError):
        make_dataset("nope")
