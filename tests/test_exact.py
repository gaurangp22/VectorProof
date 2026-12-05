import numpy as np
import pytest

from vectorproof.exact import ExactSearch, distances_to_ids, exact_knn, normalize_rows, pairwise_distances


def brute(q, x, k, metric="l2"):
    D = pairwise_distances(q, x, metric)
    n = x.shape[0]
    ids = np.broadcast_to(np.arange(n), D.shape)
    order = np.lexsort((ids, D), axis=1)[:, :k]
    return np.take_along_axis(D, order, 1), order


# ------------------------------------------------------------------ distances
def test_l2_distance_matches_definition():
    rng = np.random.default_rng(0)
    q, x = rng.normal(size=(3, 7)), rng.normal(size=(5, 7))
    D = pairwise_distances(q, x, "l2")
    for i in range(3):
        for j in range(5):
            assert D[i, j] == pytest.approx(np.sum((q[i] - x[j]) ** 2))


def test_cosine_distance_matches_definition_and_is_scale_invariant():
    rng = np.random.default_rng(1)
    q, x = rng.normal(size=(4, 6)), rng.normal(size=(9, 6))
    D = pairwise_distances(q, x, "cosine")
    for i in range(4):
        for j in range(9):
            c = q[i] @ x[j] / np.linalg.norm(q[i]) / np.linalg.norm(x[j])
            assert D[i, j] == pytest.approx(1 - c)
    assert np.allclose(pairwise_distances(3.0 * q, 0.5 * x, "cosine"), D)


def test_distance_properties():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 5))
    D = pairwise_distances(x, x, "l2")
    assert np.allclose(np.diag(D), 0)
    assert np.allclose(D, D.T)
    assert (D >= -1e-12).all()
    # triangle inequality on (non-squared) Euclidean distance
    E = np.sqrt(np.maximum(D, 0))
    for a in range(20):
        for b in range(20):
            assert (E[a, b] <= E[a] + E[:, b] + 1e-9).all()


def test_normalize_rows_handles_zero_rows():
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    n = normalize_rows(x)
    assert np.allclose(n[0], [0.6, 0.8])
    assert np.allclose(n[1], [0, 0])


# ----------------------------------------------------------------- exact k-NN
@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("n,d,k", [(50, 3, 5), (500, 16, 10), (1000, 64, 1), (64, 8, 64)])
def test_exact_matches_float64_bruteforce(metric, n, d, k):
    rng = np.random.default_rng(n + d + k)
    x = rng.normal(size=(n, d)).astype(np.float32)
    q = rng.normal(size=(17, d)).astype(np.float32)
    D, I = exact_knn(x, q, k, metric)
    Db, Ib = brute(q, x.astype(np.float64) if metric == "l2" else x, k, metric)
    assert np.array_equal(I, Ib)
    assert np.allclose(D, Db, rtol=1e-5, atol=1e-6)
    assert (np.diff(D, axis=1) >= -1e-12).all()


def test_small_batches_equal_large_batches():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3000, 20)).astype(np.float32)
    q = rng.normal(size=(40, 20)).astype(np.float32)
    a = ExactSearch(x, memory_budget_mb=0.05).search(q, 10)  # many tiny batches
    b = ExactSearch(x, memory_budget_mb=1024).search(q, 10)
    assert np.array_equal(a[1], b[1])


def test_query_in_base_returns_itself_first():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 10)).astype(np.float32)
    D, I = exact_knn(x, x[:30], 1)
    assert np.array_equal(I[:, 0], np.arange(30))
    assert np.allclose(D[:, 0], 0, atol=1e-10)


def test_duplicate_vectors_tie_break_by_id():
    x = np.zeros((6, 4), np.float32)
    x[[1, 3, 5]] = 1.0  # three identical copies
    q = np.ones((1, 4), np.float32)
    D, I = exact_knn(x, q, 3)
    assert I.tolist() == [[1, 3, 5]]
    assert np.allclose(D, 0)


def test_equidistant_ties_are_deterministic():
    # four points on a circle around the query: all at distance 1
    x = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [5, 5]], np.float32)
    q = np.zeros((1, 2), np.float32)
    D, I = exact_knn(x, q, 2)
    assert I.tolist() == [[0, 1]]
    D2, I2 = exact_knn(x[::-1].copy(), q, 2)  # reversed ids: 4->0 ... 0->4
    assert I2.tolist() == [[1, 2]]


def test_k_equals_n_returns_full_permutation():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(30, 3)).astype(np.float32)
    D, I = exact_knn(x, x[:2], 30)
    assert sorted(I[0].tolist()) == list(range(30))


def test_oversample_zero_still_correct_on_easy_data():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(400, 8)).astype(np.float32)
    q = rng.normal(size=(10, 8)).astype(np.float32)
    assert np.array_equal(ExactSearch(x, oversample=0).search(q, 5)[1], brute(q, x, 5)[1])


# ------------------------------------------------------------ invalid inputs
def test_empty_base_raises():
    with pytest.raises(ValueError, match="empty"):
        ExactSearch(np.empty((0, 4), np.float32)).search(np.zeros((1, 4), np.float32), 1)


def test_empty_query_batch_returns_empty():
    D, I = ExactSearch(np.ones((5, 4), np.float32)).search(np.empty((0, 4), np.float32), 2)
    assert D.shape == (0, 2) and I.shape == (0, 2)


@pytest.mark.parametrize("k", [0, -1, 6, 2.5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        ExactSearch(np.ones((5, 4), np.float32)).search(np.zeros((1, 4), np.float32), k)


def test_dimension_mismatch_and_bad_metric_and_nan():
    s = ExactSearch(np.ones((5, 4), np.float32))
    with pytest.raises(ValueError):
        s.search(np.zeros((1, 3), np.float32), 1)
    with pytest.raises(ValueError):
        s.search(np.zeros(4, np.float32), 1)
    with pytest.raises(ValueError):
        s.search(np.full((1, 4), np.nan, np.float32), 1)
    with pytest.raises(ValueError):
        ExactSearch(np.ones((5, 4)), metric="manhattan")
    with pytest.raises(ValueError):
        ExactSearch(np.ones(5))


def test_distances_to_ids_handles_missing():
    x = np.eye(3, dtype=np.float32)
    q = np.zeros((1, 3), np.float32)
    d = distances_to_ids(x, q, np.array([[0, -1, 2]]))
    assert d[0, 0] == pytest.approx(1) and np.isinf(d[0, 1]) and d[0, 2] == pytest.approx(1)
