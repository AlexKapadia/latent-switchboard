"""Pre-registered statistics (PREREGISTRATION.md, section 9). Pure functions: seeded, no file access.

Bootstraps draw clusters with replacement. A resample is stored as a weight per row (how often the
row's cluster was drawn), so a statistic is a function ``f(values, weights)`` with ``weights`` of
shape (resamples, rows) that returns one number per resample.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as st

N_BOOT = 20_000
TOL = 1e-12  # values closer than this to a threshold count as equal to it (floating-point rounding)
_CHUNK = 2_000


# ---------------------------------------------------------------- bootstrap


@dataclass(frozen=True)
class Interval:
    """Percentile intervals. ``low``/``high``: two-sided 95%. ``lower``/``upper``: one-sided 95%."""

    estimate: float
    low: float
    high: float
    lower: float
    upper: float
    draws: np.ndarray

    @property
    def p(self) -> float:
        return bootstrap_p(self.draws)


def interval(estimate: float, draws) -> Interval:
    draws = np.asarray(draws, float)
    if not (np.isfinite(estimate) and np.isfinite(draws).all()):
        raise ValueError("the statistic is undefined on the data or on some resample")
    low, lower, upper, high = np.percentile(draws, [2.5, 5, 95, 97.5])
    return Interval(float(estimate), float(low), float(high), float(lower), float(upper), draws)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return weights @ values / weights.sum(axis=1)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Median of the rows repeated ``weights`` times (whole numbers); mean of the middle two if even."""
    order = np.argsort(values, kind="stable")
    ordered, cumulative = values[order], np.cumsum(weights[:, order], axis=1)
    total = cumulative[:, -1:]
    middle = [np.argmax(cumulative > position, axis=1) for position in ((total - 1) // 2, total // 2)]
    return (ordered[middle[0]] + ordered[middle[1]]) / 2


def ratio_of_sums(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Sum of column 0 over sum of column 1."""
    return weights @ values[:, 0] / (weights @ values[:, 1])


STATISTICS = {"mean": weighted_mean, "median": weighted_median, "ratio": ratio_of_sums}


def cluster_bootstrap(
    values, clusters, statistic: str | Callable = "mean", n: int = N_BOOT, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Point estimate and ``n`` resampled values, drawing whole clusters with replacement."""
    values = np.asarray(values, float)
    _, code = np.unique(np.asarray(clusters), return_inverse=True)
    if len(values) == 0 or len(values) != len(code):
        raise ValueError("values and clusters must be non-empty and of equal length")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    f = STATISTICS[statistic] if isinstance(statistic, str) else statistic
    k = code.max() + 1
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, n, _CHUNK):
        counts = rng.multinomial(k, np.full(k, 1 / k), size=min(_CHUNK, n - start))
        draws.append(f(values, counts[:, code]))
    return float(f(values, np.ones((1, len(values)), int))[0]), np.concatenate(draws)


def bootstrap_interval(values, clusters, statistic="mean", n: int = N_BOOT, seed: int = 0) -> Interval:
    return interval(*cluster_bootstrap(values, clusters, statistic, n, seed))


def bootstrap_p(draws) -> float:
    """Two-sided p-value for "the effect is zero": 2 x min(share <= 0, share >= 0), +1 corrected."""
    draws = np.asarray(draws)
    tail = min((draws <= 0).sum(), (draws >= 0).sum())
    return min(1.0, 2 * (int(tail) + 1) / (len(draws) + 1))


def one_sided_p(draws, threshold: float, strict: bool = True) -> float:
    """p-value for "the effect does not exceed the threshold", +1 corrected.

    ``strict``: a draw equal to the threshold counts against the claim ("above"); otherwise it
    counts for it ("at least").
    """
    draws = np.asarray(draws)
    against = draws <= threshold + TOL if strict else draws < threshold - TOL
    return (int(against.sum()) + 1) / (len(draws) + 1)


def _check_units(units, *arrays) -> None:
    if len(set(units)) != len(units):
        raise ValueError("each unit must occur once: average its repeats first")
    if any(len(a) != len(units) for a in arrays):
        raise ValueError("inputs differ in length")


def paired_cluster_diff(a, b, units, clusters, n: int = N_BOOT, seed: int = 0) -> Interval:
    """Mean of a - b over units. ``a[i]`` and ``b[i]`` belong to ``units[i]``, repeats averaged."""
    _check_units(units, a, b, clusters)
    return bootstrap_interval(np.asarray(a, float) - np.asarray(b, float), clusters, "mean", n, seed)


# ---------------------------------------------------------------- H1


def noninferiority(diff_distribution, margin: float) -> str:
    """Section 9: non-inferior if the one-sided 95% lower bound is above -margin; inferior if the
    two-sided 95% upper bound is below -margin; otherwise inconclusive."""
    draws = np.asarray(diff_distribution, float)
    if len(draws) == 0 or not np.isfinite(draws).all():
        raise ValueError("the distribution must be non-empty and finite")
    if not margin > 0:
        raise ValueError("the margin must be positive")
    lower, upper = np.percentile(draws, [5, 97.5])
    if lower > -margin + TOL:
        return "non-inferior"
    if upper < -margin - TOL:
        return "inferior"
    return "inconclusive"


def median_time_reduction(ours, reference, units, clusters, n: int = N_BOOT, seed: int = 0) -> Interval:
    """R = 1 - median(ours) / median(reference) over tasks. ``.lower`` is the bound section 9 uses."""
    _check_units(units, ours, reference, clusters)
    values = np.column_stack([ours, reference]).astype(float)
    if not (values > 0).all():
        raise ValueError("times must be positive")

    def reduction(v, w):
        return 1 - weighted_median(v[:, 0], w) / weighted_median(v[:, 1], w)

    return bootstrap_interval(values, clusters, reduction, n, seed)


def time_criterion(lower_bound: float, m: float) -> bool:
    """Met if the one-sided 95% lower bound of R is at least M."""
    if not (np.isfinite(lower_bound) and np.isfinite(m)):
        raise ValueError("the bound and M must be finite")
    return bool(lower_bound >= m - TOL)


def speedup_bound(p: float) -> float:
    """Largest speed-up from removing a share p of the time: 1 / (1 - p) (Lean: ``speedup_le``)."""
    if not 0 <= p < 1:
        raise ValueError("p must be in [0, 1)")
    return 1 / (1 - p)


def routing_share_summary(shares, clusters, n: int = N_BOOT, seed: int = 0) -> dict[str, Interval]:
    """Mean and median over tasks of the routing share, with cluster-bootstrap intervals."""
    shares = np.asarray(shares, float)
    if not ((shares >= 0) & (shares <= 1)).all():
        raise ValueError("shares must be in [0, 1]")
    return {s: bootstrap_interval(shares, clusters, s, n, seed) for s in ("mean", "median")}


def detectable_margin(
    diffs, clusters, n_clusters: int, tasks_per_cluster: int | None = None,
    power: float = 0.8, n_sim: int = 2_000, n_boot: int = 2_000, seed: int = 0,
) -> float:
    """Smallest non-inferiority margin that a design passes with the given power if the true
    difference is zero, by simulation from pilot per-task differences.

    The pilot differences are centred at zero. A simulated study draws ``n_clusters`` pilot clusters
    with replacement, whole, or with ``tasks_per_cluster`` tasks drawn with replacement inside each.
    Its one-sided 95% lower bound L comes from the same cluster bootstrap as the real test. It
    passes at margin m if L > -m, so the answer is minus the (1 - power) quantile of L.
    The pilot must use the number of repeats per task planned for the real study.
    """
    diffs = np.asarray(diffs, float)
    _, code = np.unique(np.asarray(clusters), return_inverse=True)
    if len(diffs) != len(code) or code.max() < 1:
        raise ValueError("need one cluster label per difference and at least two clusters")
    if not np.isfinite(diffs).all():
        raise ValueError("differences must be finite")
    diffs = diffs - diffs.mean()
    k = code.max() + 1
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, k, (n_clusters, n_sim))
    if tasks_per_cluster is None:
        sums, sizes = np.bincount(code, diffs)[drawn], np.bincount(code)[drawn]
    else:
        order, size = np.argsort(code, kind="stable"), np.bincount(code)
        first = np.cumsum(size) - size
        pick = rng.integers(0, size[drawn], (tasks_per_cluster, n_clusters, n_sim))
        sums = diffs[order][first[drawn] + pick].sum(axis=0)
        sizes = np.full(drawn.shape, tasks_per_cluster)
    counts = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_boot)
    bounds = np.percentile((counts @ sums) / (counts @ sizes), 5, axis=0)
    return float(max(0.0, -np.quantile(bounds, 1 - power)))


# ---------------------------------------------------------------- seeds


@dataclass(frozen=True)
class SeedInterval:
    mean: float
    sd: float
    low: float
    high: float
    p: float
    boot_low: float
    boot_high: float


def paired_seed_interval(diffs, n: int = N_BOOT, seed: int = 0) -> SeedInterval:
    """Mean and 95% t-interval of paired differences across seeds, the matching two-sided p-value,
    and a percentile bootstrap over seeds as a second opinion."""
    diffs = np.asarray(diffs, float)
    if len(diffs) < 2 or not np.isfinite(diffs).all():
        raise ValueError("need at least two finite differences")
    mean, sd = float(diffs.mean()), float(diffs.std(ddof=1))
    half = float(st.t.ppf(0.975, len(diffs) - 1)) * sd / len(diffs) ** 0.5
    if sd > 0:
        p = float(2 * st.t.sf(abs(mean) / (sd / len(diffs) ** 0.5), len(diffs) - 1))
    else:
        p = 1.0 if mean == 0 else 0.0
    boot = bootstrap_interval(diffs, np.arange(len(diffs)), "mean", n, seed)
    return SeedInterval(mean, sd, mean - half, mean + half, p, boot.low, boot.high)


def two_level_bootstrap(values, n: int = N_BOOT, seed: int = 0) -> Interval:
    """Mean of ``values[pretrain_seed][label_draw]``: resample seeds, then draws within each seed."""
    values = np.asarray(values, float)  # a ragged table raises here
    if values.ndim != 2:
        raise ValueError("values must be a complete seeds x draws table")
    s, d = values.shape
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, s, (n, s, 1))
    return interval(values.mean(), values[rows, rng.integers(0, d, (n, s, d))].mean(axis=(1, 2)))


# ---------------------------------------------------------------- multiplicity


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values, in the order given."""
    p = np.asarray(p_values, float)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p-values must be in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


# ---------------------------------------------------------------- AUROC


def pooled_auroc(scores, outcomes) -> float:
    """P(score of a positive > score of a negative), ties one half. NaN with one class only."""
    scores, positive = np.asarray(scores, float), np.asarray(outcomes).astype(bool)
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if not n1 or not n0:
        return float("nan")
    ranks = st.rankdata(scores)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def task_pairs(scores, outcomes, tasks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each task with both outcomes: its name, pairs won by the failed run, number of pairs."""
    scores, failed, tasks = np.asarray(scores, float), np.asarray(outcomes).astype(bool), np.asarray(tasks)
    if not len(scores) == len(failed) == len(tasks):
        raise ValueError("inputs differ in length")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    names, code = np.unique(tasks, return_inverse=True)
    n1 = np.bincount(code, failed, len(names))
    pairs = n1 * (np.bincount(code, minlength=len(names)) - n1)
    kept = np.flatnonzero(pairs)
    order = np.argsort(code, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(code))[:-1])
    wins = np.array([pooled_auroc(scores[groups[i]], failed[groups[i]]) * pairs[i] for i in kept])
    return names[kept], wins, pairs[kept]


@dataclass(frozen=True)
class WithinTask:
    pooled: Interval  # over pairs: the primary statistic
    per_task: Interval  # mean over tasks
    n_tasks: int
    n_pairs: int


def within_task_auroc(scores, outcomes, tasks, n: int = N_BOOT, seed: int = 0) -> WithinTask:
    """``outcomes`` is true for a failed run. Tasks without both outcomes are ignored."""
    names, wins, pairs = task_pairs(scores, outcomes, tasks)
    if not len(names):
        raise ValueError("no task has both outcomes")
    return WithinTask(
        bootstrap_interval(np.column_stack([wins, pairs]), names, "ratio", n, seed),
        bootstrap_interval(wins / pairs, names, "mean", n, seed),
        len(names), int(pairs.sum()),
    )


@dataclass(frozen=True)
class PrefixAUC:
    value: float
    lengths_used: int
    lengths_skipped: int


def weighted_prefix_auc(y, score, prefix_length) -> PrefixAUC:
    """AUC per prefix length, averaged with weight = number of prefixes of that length. Lengths
    with one class are skipped, get no weight, and are counted."""
    y, score, prefix_length = np.asarray(y), np.asarray(score, float), np.asarray(prefix_length)
    if not len(y) == len(score) == len(prefix_length):
        raise ValueError("inputs differ in length")
    masks = [prefix_length == k for k in np.unique(prefix_length)]
    aucs = np.array([pooled_auroc(score[m], y[m]) for m in masks])
    sizes, used = np.array([m.sum() for m in masks]), np.isfinite(aucs)
    value = float(np.average(aucs[used], weights=sizes[used])) if used.any() else float("nan")
    return PrefixAUC(value, int(used.sum()), int((~used).sum()))


# ---------------------------------------------------------------- effect sizes


def paired_effect_size(a, b) -> float:
    """Paired standardised mean difference d_z = mean(a - b) / sd(a - b), sd with n - 1.
    NaN when all differences are equal."""
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    return float(d.mean() / sd) if sd > TOL else float("nan")


def percentage_points(a, b) -> float:
    """Difference of two rates in percentage points: 100 x (mean(a) - mean(b))."""
    return float(100 * (np.mean(a) - np.mean(b)))
