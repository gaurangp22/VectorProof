import numpy as np
import pytest

from vectorproof.metrics import (
    bootstrap_ci,
    expansion,
    failure_rate,
    lid_mle,
    lower_confidence_bound_quantile,
    min_queries_for_quantile_bound,
    paired_bootstrap_diff,
    quantile_ci,
    recall_per_query,
    summarize,
    tie_aware_recall,
)


def test_recall_basic_cases():
    true = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    assert recall_per_query(true, true).tolist() == [1.0, 1.0]
    approx = np.array([[4, 3, 9, 9], [-1, -1, -1, -1]])
    assert recall_per_query(approx, true).tolist() == [0.5, 0.0]
    # order inside the top-k does not matter
    assert recall_per_query(true[:, ::-1], true).tolist() == [1.0, 1.0]


def test_recall_at_smaller_k_uses_prefixes():
    true = np.array([[1, 2, 3, 4]])
    approx = np.array([[2, 1, 7, 8]])
    assert recall_per_query(approx, true, k=1)[0] == 0.0
    assert recall_per_query(approx, true, k=2)[0] == 1.0
    assert recall_per_query(approx, true, k=4)[0] == 0.5


def test_recall_invalid():
    with pytest.raises(ValueError):
        recall_per_query(np.zeros((2, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        recall_per_query(np.zeros((2, 3)), np.zeros((2, 3)), k=4)


def test_tie_aware_recall_credits_equidistant_alternative():
    # query at origin; points 0,1 at distance 1; point 2 at distance 1 too; point 3 far
    x = np.array([[1, 0], [0, 1], [-1, 0], [9, 9]], np.float32)
    q = np.zeros((1, 2), np.float32)
    true_d = np.array([[1.0, 1.0]])
    true_i = np.array([[0, 1]])
    approx = np.array([[0, 2]])  # 2 is as close as 1
    assert recall_per_query(approx, true_i)[0] == 0.5
    assert tie_aware_recall(x, q, approx, true_d)[0] == 1.0
    # a far point is not credited; duplicates count once
    assert tie_aware_recall(x, q, np.array([[0, 3]]), true_d)[0] == 0.5
    assert tie_aware_recall(x, q, np.array([[0, 0]]), true_d)[0] == 0.5


def test_summary_and_failure_rate():
    r = np.r_[np.ones(95), np.zeros(5)]
    s = summarize(r)
    assert s["mean"] == pytest.approx(0.95)
    assert s["min"] == 0 and s["frac_lt_0.5"] == pytest.approx(0.05)
    assert s["p10"] == 1.0
    assert failure_rate(r, 1.0) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        summarize(np.array([]))


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = rng.normal(size=50)
    big = rng.normal(size=5000)
    e, lo, hi = bootstrap_ci(small)
    assert lo <= e <= hi
    _, lo2, hi2 = bootstrap_ci(big)
    assert (hi2 - lo2) < (hi - lo)


def test_bootstrap_is_reproducible():
    v = np.arange(100.0)
    assert bootstrap_ci(v, seed=3) == bootstrap_ci(v, seed=3)


def test_paired_diff_detects_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    d, lo, hi = paired_bootstrap_diff(a + 0.3, a)
    assert d == pytest.approx(0.3) and lo > 0.29 and hi < 0.31  # zero-variance paired noise


def test_quantile_ci_coverage_by_simulation():
    """Empirical coverage of the distribution-free interval is >= nominal."""
    rng = np.random.default_rng(2)
    p, n, trials = 0.05, 400, 400
    true_q = -1.6448536  # 5th percentile of N(0,1)
    cover = 0
    for _ in range(trials):
        _, lo, hi = quantile_ci(rng.normal(size=n), p, 0.9)
        cover += lo <= true_q <= hi
    assert cover / trials >= 0.87  # nominal 0.90, small simulation slack


def test_quantile_ci_small_sample_is_unbounded():
    _, lo, hi = quantile_ci(np.arange(10.0), 0.05, 0.95)
    assert lo == -np.inf


def test_lower_bound_and_min_queries():
    n_min = min_queries_for_quantile_bound(0.05, 0.95)
    assert n_min == 59  # (0.95)^59 < 0.05 <= (0.95)^58
    assert lower_confidence_bound_quantile(np.arange(58.0), 0.05) == -np.inf
    assert np.isfinite(lower_confidence_bound_quantile(np.arange(59.0), 0.05))


def test_lid_of_uniform_ball_is_close_to_dimension():
    """For uniform data in R^m the LID of an interior point is m."""
    rng = np.random.default_rng(3)
    for m in (2, 5, 10):
        x = rng.random((60000, m))
        q = np.full((1, m), 0.5)
        d = np.sort(((x - q) ** 2).sum(1))[None, :100]
        assert abs(lid_mle(d)[0] - m) / m < 0.35


def test_lid_degenerate_and_expansion():
    assert np.isnan(lid_mle(np.zeros((1, 5)))[0])
    d = np.array([[1.0, 4.0, 9.0, 16.0]])  # r = 1,2,3,4
    assert expansion(d, k=2)[0] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        expansion(d, k=3)
