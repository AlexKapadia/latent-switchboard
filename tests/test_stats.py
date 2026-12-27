import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as hs

from eventjepa import stats as S


# ---------------------------------------------------------------- bootstrap


def test_weighted_median_equals_median_of_repeated_rows():
    rng = np.random.default_rng(0)
    values = rng.integers(0, 9, 12).astype(float)
    weights = rng.integers(0, 4, (200, 12))
    weights = weights[weights.sum(axis=1) > 0]
    direct = [np.median(np.repeat(values, w)) for w in weights]
    np.testing.assert_allclose(S.weighted_median(values, weights), direct)


def test_bootstrap_keeps_clusters_whole():
    # clusters {0, 0, 0} and {1}: draws are AA (mean 0), AB (1/4), BB (1), with odds 1:2:1
    estimate, draws = S.cluster_bootstrap([0, 0, 0, 1], ["a", "a", "a", "b"], "mean", 20_000, 1)
    assert estimate == 0.25 and len(draws) == 20_000
    values, counts = np.unique(draws, return_counts=True)
    np.testing.assert_allclose(values, [0, 0.25, 1])
    np.testing.assert_allclose(counts / 20_000, [0.25, 0.5, 0.25], atol=0.015)


def test_bootstrap_is_seeded_and_accepts_a_callable():
    args = ([1.0, 5.0, 2.0], [0, 1, 2])
    a, b = (S.cluster_bootstrap(*args, "median", 3_000, 7)[1] for _ in range(2))
    np.testing.assert_array_equal(a, b)
    c = S.cluster_bootstrap(*args, S.weighted_median, 3_000, 7)[1]
    np.testing.assert_array_equal(a, c)
    assert not np.array_equal(a, S.cluster_bootstrap(*args, "median", 3_000, 8)[1])


@pytest.mark.parametrize("values, clusters", [([], []), ([1, 2], [0]), ([1, np.nan], [0, 1])])
def test_bootstrap_rejects_bad_input(values, clusters):
    with pytest.raises(ValueError):
        S.cluster_bootstrap(values, clusters)


def test_coverage_with_clusters():
    """Truth 0, 40 clusters of 8, intra-cluster correlation 0.5, 400 studies: the cluster interval
    covers 95% within 4 points (simulation error is 1.1 points); the row bootstrap covers under 75%."""
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(40), 8)
    hits = np.zeros(2)
    for study in range(400):
        x = rng.normal(size=40)[clusters] + rng.normal(size=320)
        for j, c in enumerate((clusters, np.arange(320))):
            i = S.bootstrap_interval(x, c, "mean", 1_000, study)
            hits[j] += i.low <= 0 <= i.high
    clustered, plain = hits / 400
    assert 0.91 <= clustered <= 0.99
    assert plain < 0.75


def test_paired_cluster_diff():
    i = S.paired_cluster_diff([1, 1, 0.5], [0, 1, 0], ["t1", "t2", "t3"], [0, 0, 1], 5_000)
    assert i.estimate == pytest.approx(0.5)  # differences 1, 0, 0.5; both clusters have mean 0.5
    assert (i.low, i.lower, i.upper, i.high) == pytest.approx((0.5,) * 4)
    i = S.paired_cluster_diff([1, 0, 0, 1], [0, 0, 1, 0], list("abcd"), [0, 1, 2, 3])
    assert i.low <= i.lower <= i.estimate <= i.upper <= i.high
    np.testing.assert_allclose([i.low, i.lower], np.percentile(i.draws, [2.5, 5]))
    with pytest.raises(ValueError, match="once"):
        S.paired_cluster_diff([1, 1], [0, 0], ["t", "t"], [0, 0])


def test_bootstrap_p():
    assert S.bootstrap_p([1] * 99) == pytest.approx(2 / 100)  # never 0
    assert S.bootstrap_p([-1] * 4 + [1] * 95) == pytest.approx(2 * 5 / 100)
    assert S.bootstrap_p([0] * 10) == 1
    assert S.one_sided_p([0.1, 0.2, 0.3], 0.1) == 2 / 4  # equal is not above
    assert S.one_sided_p([0.1, 0.2, 0.3], 0.1, strict=False) == 1 / 4  # equal is at least


# ---------------------------------------------------------------- H1


def test_noninferiority_three_verdicts():
    spread = np.linspace(-0.01, 0.01, 1001)
    assert S.noninferiority(spread, 0.02) == "non-inferior"
    assert S.noninferiority(spread - 0.05, 0.02) == "inferior"
    assert S.noninferiority(spread - 0.02, 0.02) == "inconclusive"


def test_noninferiority_boundary_is_strict():
    assert S.noninferiority(np.full(100, -0.02), 0.02) == "inconclusive"  # neither above nor below
    assert S.noninferiority(np.full(100, 0.58 - 0.6), 0.02) == "inconclusive"  # -0.02 up to rounding
    assert S.noninferiority(np.full(100, -0.0199), 0.02) == "non-inferior"
    assert S.noninferiority(np.full(100, -0.0201), 0.02) == "inferior"


def test_noninferiority_uses_the_one_sided_bound_below_and_the_two_sided_bound_above():
    draws = np.linspace(0, 1, 1001)  # percentiles: 5th 0.05, 2.5th 0.025, 95th 0.95, 97.5th 0.975
    assert S.noninferiority(draws - 0.05 - 0.02 + 0.01, 0.02) == "non-inferior"  # 2.5th is below
    assert S.noninferiority(draws - 0.96 - 0.02, 0.02) == "inconclusive"  # 95th is below, 97.5th is not
    assert S.noninferiority(draws - 0.98 - 0.02, 0.02) == "inferior"
    for bad in ([], [np.nan]):
        with pytest.raises(ValueError):
            S.noninferiority(bad, 0.02)


def test_median_time_reduction():
    i = S.median_time_reduction([6, 8, 100], [10, 20, 30], ["a", "b", "c"], [0, 1, 2])
    assert i.estimate == pytest.approx(1 - 8 / 20)
    scaled = S.median_time_reduction([9, 18, 27], [10, 20, 30], ["a", "b", "c"], [0, 1, 2])
    assert (scaled.lower, scaled.upper) == pytest.approx((0.1, 0.1))
    assert S.time_criterion(scaled.lower, 0.1) and not S.time_criterion(scaled.lower, 0.101)
    with pytest.raises(ValueError):
        S.median_time_reduction([0], [1], ["a"], [0])


def test_routing_share_summary():
    out = S.routing_share_summary([0.1, 0.1, 0.4], ["a", "a", "b"])
    assert out["mean"].estimate == pytest.approx(0.2) and out["median"].estimate == pytest.approx(0.1)
    assert out["mean"].low == pytest.approx(0.1) and out["mean"].high == pytest.approx(0.4)
    with pytest.raises(ValueError):
        S.routing_share_summary([1.2], ["a"])


# Lean: speedup_eq_time_ratio, speedup_le, speedup_tenth
@given(hs.floats(0.1, 1e4), hs.floats(0, 0.99), hs.floats(0, 0.99), hs.floats(1, 1e6))
def test_speedup_bound_properties(total, p, q, k):
    routing = p * total
    assert S.speedup_bound(p) == pytest.approx(total / (total - routing))
    assert S.speedup_bound(min(p, q)) <= S.speedup_bound(max(p, q))
    assert 1 / ((1 - p) + p / k) <= S.speedup_bound(p) * (1 + 1e-12)


def test_speedup_bound_values():
    assert S.speedup_bound(0.1) == pytest.approx(10 / 9) and S.speedup_bound(0) == 1
    with pytest.raises(ValueError):
        S.speedup_bound(1)


def test_detectable_margin_matches_the_normal_formula_and_has_the_stated_power():
    rng = np.random.default_rng(0)
    pilot = rng.normal(0.3, 0.4, 400)  # one task per cluster; a non-zero pilot mean is removed
    margin = S.detectable_margin(pilot, np.arange(400), n_clusters=100, seed=1)
    assert margin == pytest.approx((1.645 + 0.842) * pilot.std() / 10, rel=0.08)
    passed, centred = 0, pilot - pilot.mean()
    for study in range(400):
        x = rng.choice(centred, 100)
        passed += S.noninferiority(S.cluster_bootstrap(x, np.arange(100), "mean", 1_000, study)[1], margin) == "non-inferior"
    assert passed / 400 == pytest.approx(0.8, abs=0.07)


def test_detectable_margin_grows_with_clustering_and_shrinks_with_size():
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(30), 5)
    pilot = rng.normal(size=30)[clusters] + rng.normal(size=150)
    small, large = (S.detectable_margin(pilot, clusters, n) for n in (20, 80))
    assert small > large > 0
    shuffled = S.detectable_margin(pilot, rng.permutation(clusters), 20)
    assert small > 1.3 * shuffled
    assert S.detectable_margin(pilot, clusters, 20, tasks_per_cluster=10) < small * 1.1
    assert S.detectable_margin([0, 0], [0, 1], 10) == 0


# ---------------------------------------------------------------- seeds


def test_five_seed_half_width_is_1_24_standard_deviations():
    i = S.paired_seed_interval([0.01, 0.02, 0.03, 0.04, 0.05])
    assert i.mean == pytest.approx(0.03) and i.sd == pytest.approx(math.sqrt(0.00025))
    assert (i.high - i.mean) / i.sd == pytest.approx(1.24, abs=0.005)
    assert 0.02 / ((i.high - i.mean) / i.sd) == pytest.approx(0.016, abs=0.0005)  # section 9
    assert i.p == pytest.approx(0.01324, abs=1e-4)  # t = 3 sqrt(2) on 4 degrees of freedom
    assert i.low < i.boot_low < i.mean < i.boot_high < i.high


def test_seed_interval_and_p_agree():
    rng = np.random.default_rng(0)
    for _ in range(100):
        i = S.paired_seed_interval(rng.normal(1, 1, 5), n=100)
        assert (i.low > 0 or i.high < 0) == (i.p < 0.05)
    assert S.paired_seed_interval([0.0, 0.0]).p == 1 and S.paired_seed_interval([1.0, 1.0]).p == 0
    with pytest.raises(ValueError):
        S.paired_seed_interval([1.0])


def test_two_level_bootstrap():
    # no spread within seeds: the same as a bootstrap over the seed means {0, 1}
    i = S.two_level_bootstrap([[0, 0, 0], [1, 1, 1]])
    assert i.estimate == 0.5
    np.testing.assert_allclose(np.unique(i.draws, return_counts=True)[1] / 20_000, [0.25, 0.5, 0.25], atol=0.015)
    # equal seeds: only draw noise, variance = (var / draws) / seeds
    x = np.tile([0.0, 1.0], (5, 5))
    assert S.two_level_bootstrap(x).draws.std() == pytest.approx(math.sqrt(0.25 / 10 / 5), rel=0.03)
    with pytest.raises(ValueError):
        S.two_level_bootstrap([[1, 2], [3]])


# ---------------------------------------------------------------- multiplicity


def test_holm_worked_example():
    # by hand: 0.01 x 4 = 0.04; 0.02 x 3 = 0.06; 0.03 x 2 = 0.06; 0.04 x 1 = 0.04, raised to 0.06
    np.testing.assert_allclose(S.holm([0.04, 0.01, 0.03, 0.02]), [0.06, 0.04, 0.06, 0.06])
    # 0.005 x 3 = 0.015; 0.011 x 2 = 0.022; 0.02 x 1 = 0.02, raised to 0.022: all rejected at 5%
    np.testing.assert_allclose(S.holm([0.005, 0.011, 0.02]), [0.015, 0.022, 0.022])
    np.testing.assert_allclose(S.holm([0.9, 0.8]), [1, 1])
    with pytest.raises(ValueError):
        S.holm([np.nan])


# ---------------------------------------------------------------- AUROC


def test_within_task_auroc_constructed_cases():
    tasks, failed = ["a", "a", "b", "b", "b"], [1, 0, 1, 0, 0]
    for scores, expected in (([2, 1, 9, 8, 7], 1), ([1, 2, 7, 8, 9], 0), ([1] * 5, 0.5)):
        r = S.within_task_auroc(scores, failed, tasks, n=500)
        assert r.pooled.estimate == r.per_task.estimate == expected
        assert (r.n_tasks, r.n_pairs) == (2, 3)
    # task a wins 1 of 1 pairs, task b 0 of 2: 1/3 over pairs, 1/2 over tasks
    r = S.within_task_auroc([2, 1, 1, 2, 3], failed, tasks, n=500)
    assert r.pooled.estimate == pytest.approx(1 / 3) and r.per_task.estimate == 0.5


def test_within_task_auroc_ignores_tasks_with_one_outcome_and_difficulty():
    scores, failed, tasks = [2, 1, 50, 60, -5], [1, 0, 0, 0, 1], ["a", "a", "b", "b", "c"]
    r = S.within_task_auroc(scores, failed, tasks, n=100)
    assert (r.n_tasks, r.n_pairs, r.pooled.estimate) == (1, 1, 1)
    assert S.pooled_auroc(scores, failed) == pytest.approx(1 / 6)  # difficulty reverses it
    with pytest.raises(ValueError, match="both outcomes"):
        S.within_task_auroc([1, 2], [1, 1], ["a", "a"])


def lean_auc(positive, negative):
    """The definition in lean/STATEMENTS.md, section 5."""
    return np.mean([[(p > n) + 0.5 * (p == n) for n in negative] for p in positive])


@given(hs.lists(hs.tuples(hs.integers(-20, 20), hs.booleans(), hs.integers(0, 3)), min_size=2, max_size=40))
def test_auc_equals_the_lean_definition_and_is_invariant(rows):
    scores, failed, tasks = (np.array(c) for c in zip(*rows, strict=True))
    moved = np.exp(scores / 10) + scores  # strictly increasing, and exact enough to keep order and ties
    value = S.pooled_auroc(scores, failed)
    if failed.all() or not failed.any():
        assert math.isnan(value)
        return
    assert value == pytest.approx(lean_auc(scores[failed], scores[~failed])) and 0 <= value <= 1
    assert S.pooled_auroc(moved, failed) == value
    for a, b in zip(S.task_pairs(scores, failed, tasks), S.task_pairs(moved, failed, tasks), strict=True):
        np.testing.assert_array_equal(a, b)


def test_weighted_prefix_auc_equals_a_direct_computation():
    rng = np.random.default_rng(0)
    length = rng.integers(1, 6, 300)
    y, score = rng.integers(0, 2, 300), rng.normal(size=300).round(1)
    y[length == 5] = 1  # one class only
    total = weight = 0
    for k in range(1, 5):
        m = length == k
        total += m.sum() * lean_auc(score[m & (y == 1)], score[m & (y == 0)])
        weight += m.sum()
    r = S.weighted_prefix_auc(y, score, length)
    assert r.value == pytest.approx(total / weight)
    assert (r.lengths_used, r.lengths_skipped) == (4, 1)
    assert math.isnan(S.weighted_prefix_auc([1, 1], [0, 1], [1, 2]).value)


# ---------------------------------------------------------------- effect sizes


def test_effect_sizes():
    assert S.paired_effect_size([3, 5, 7], [1, 2, 3]) == pytest.approx(3.0)  # differences 2, 3, 4; sd 1
    assert math.isnan(S.paired_effect_size([1, 2], [0, 1]))
    assert S.percentage_points([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(25)
