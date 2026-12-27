import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eventjepa.metrics import accuracy, auc
from eventjepa.probe import labelled_subset, linear_probe
from eventjepa.router import RandomRouter, RoundRobinRouter, Router

TRANSFORMS = [lambda s: 3 * s + 7, lambda s: s**3, np.arctan, lambda s: np.exp(s / 100)]


@settings(deadline=None)
@given(
    st.lists(st.tuples(st.integers(0, 1), st.integers(-100, 100)), min_size=2, max_size=40),
    st.sampled_from(TRANSFORMS),
)
def test_auc_is_invariant_to_increasing_transforms(pairs, transform):
    """Integer scores keep the transforms strictly increasing in floating point."""
    y, s = np.array(pairs).T
    before, after = auc(y, s), auc(y, transform(s.astype(float)))
    assert (math.isnan(before) and math.isnan(after)) or before == pytest.approx(after, abs=1e-12)


def test_auc_and_accuracy_values():
    assert math.isnan(auc([1, 1], [0.2, 0.3]))
    assert auc([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.4]) == pytest.approx(0.875)
    assert accuracy([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.4]) == 0.75


def test_labelled_subsets_are_nested_and_stratified():
    y = np.array([0] * 80 + [1] * 20)
    small, large = labelled_subset(y, 0.1, 0), labelled_subset(y, 0.5, 0)
    assert set(small) < set(large)
    assert len(small) == 10 and y[small].sum() == 2
    assert len(labelled_subset(y, 1.0, 0)) == 100


def test_probe_finds_a_linear_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 5))
    y = (x[:, 0] + 0.5 * rng.normal(size=600) > 0).astype(int)
    parts = [(x[i : i + 200], y[i : i + 200]) for i in (0, 200, 400)]
    assert linear_probe(*parts, fraction=1.0, seed=0)["auc"] > 0.9


def test_routers():
    options = ["a", "b", "c"]
    rr = RoundRobinRouter()
    assert [rr.route(None, options).chosen for _ in range(4)] == ["a", "b", "c", "a"]
    one, two = RandomRouter(1), RandomRouter(1)
    picks = [one.route(None, options).chosen for _ in range(50)]
    assert picks == [two.route(None, options).chosen for _ in range(50)]
    assert set(picks) == set(options)
    for router in (rr, one):
        assert isinstance(router, Router)
        with pytest.raises(ValueError):
            router.route(None, [])
