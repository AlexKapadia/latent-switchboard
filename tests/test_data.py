import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eventjepa.data import (
    UNK_ID, Featurizer, canonicalise, collate, load_xes, make_synthetic_log, prefix_log, temporal_split,
)

EPOCH = pd.Timestamp("2024-01-01", tz="UTC")


@st.composite
def logs(draw, min_cases=1, max_cases=12):
    """Random small logs; coarse times make ties and overlapping cases common."""
    rows = []
    for c in range(draw(st.integers(min_cases, max_cases))):
        t = draw(st.integers(0, 20))
        for _ in range(draw(st.integers(1, 6))):
            t += draw(st.integers(0, 5))
            act, res = draw(st.sampled_from("abcd")), draw(st.sampled_from("xyz"))
            rows.append((f"c{c}", act, res, EPOCH + pd.Timedelta(hours=t), c % 2))
    return canonicalise(
        pd.DataFrame(rows, columns=["case_id", "activity", "resource", "timestamp", "outcome"])
    )


@settings(deadline=None)
@given(logs(), st.integers(1, 6))
def test_prefix_contains_no_future_events(log, k):
    prefix = prefix_log(log, k)
    for case_id, full in log.groupby("case_id"):
        got = prefix[prefix["case_id"] == case_id]
        if len(full) < k:
            assert got.empty
            continue
        pd.testing.assert_frame_equal(got.reset_index(drop=True), full.head(k).reset_index(drop=True))
        assert (full["timestamp"].iloc[k:] >= got["timestamp"].max()).all()


@settings(deadline=None)
@given(logs(), st.integers(1, 6))
def test_prefix_features_ignore_the_future(log, k):
    """Encoding the whole case and cutting it equals encoding the prefix alone."""
    f = Featurizer(log)
    whole = {c.case_id: c for c in f.encode(log)}
    for p in f.encode(prefix_log(log, k)):
        assert len(p) == k
        for name in ("activity", "resource", "times"):
            np.testing.assert_array_equal(getattr(p, name), getattr(whole[p.case_id], name)[:k])


@settings(deadline=None)
@given(logs(min_cases=5), st.booleans())
def test_temporal_split(log, strict):
    starts = log.groupby("case_id")["timestamp"].min()
    s = temporal_split(log, 0.6, 0.2, strict=strict)
    ids = [set(part["case_id"]) for part in (s.train, s.val, s.test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(set().union(*ids)) + s.n_dropped == len(starts)
    assert starts[list(ids[1])].max() <= starts[list(ids[2])].min()
    if ids[0]:
        assert starts[list(ids[0])].max() <= starts[list(ids[1])].min() == s.split_time
        assert starts[list(ids[0])].max() <= starts[list(ids[2])].min()
    if strict:
        assert (s.train["timestamp"] <= s.split_time).all()
    else:
        assert s.n_dropped == 0


def test_strict_mode_drops_only_overlapping_cases():
    def case(name, *hours):
        return [(name, "a", "x", EPOCH + pd.Timedelta(hours=h)) for h in hours]

    rows = case("c0", 0, 1) + case("c1", 1, 99) + case("c2", 2, 10) + case("c3", 10, 12) + case("c4", 20)
    log = canonicalise(pd.DataFrame(rows, columns=["case_id", "activity", "resource", "timestamp"]))
    strict = temporal_split(log, 0.6, 0.2, strict=True)
    assert set(strict.train["case_id"]) == {"c0", "c2"}  # c1 ends after c3 starts
    assert strict.n_dropped == 1
    assert set(temporal_split(log, 0.6, 0.2, strict=False).train["case_id"]) == {"c0", "c1", "c2"}


def test_vocabulary_and_scaling_come_from_training_only():
    log = make_synthetic_log(100, seed=0)
    split = temporal_split(log)
    test = split.test.copy()
    test.loc[test.index[0], ["activity", "resource"]] = ["new activity", "new resource"]
    f = Featurizer(split.train)
    assert set(f.activities.ids) == set(split.train["activity"])
    assert set(f.resources.ids) == set(split.train["resource"])
    first = f.encode(test)[0]
    assert first.activity[0] == UNK_ID and first.resource[0] == UNK_ID
    train_times = np.concatenate([c.times for c in f.encode(split.train)])
    np.testing.assert_allclose(train_times.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(train_times.std(axis=0), 1, atol=1e-4)


def test_synthetic_log_is_deterministic():
    a, b = make_synthetic_log(50, seed=3), make_synthetic_log(50, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(make_synthetic_log(50, seed=4))


def test_synthetic_outcome_depends_on_hidden_type():
    log, types = make_synthetic_log(1000, seed=0, return_types=True)
    assert "case_type" not in log.columns
    rates = log.groupby("case_id")["outcome"].first().groupby(types).mean()
    assert rates[0] < 0.2 and rates[3] > 0.8
    assert rates.is_monotonic_increasing


def test_collate_pads_and_truncates():
    cases = Featurizer(make_synthetic_log(5, seed=0)).encode(make_synthetic_log(5, seed=0))
    batch = collate(cases, max_len=10)
    assert batch["activity"].shape[1] <= 10
    for i, n in enumerate(batch["lengths"].tolist()):
        assert n == min(len(cases[i]), 10)
        assert (batch["activity"][i, :n] > 0).all() and (batch["activity"][i, n:] == 0).all()


def test_canonicalise_rejects_bad_logs():
    good = make_synthetic_log(5, seed=0)
    with pytest.raises(ValueError):
        canonicalise(good.drop(columns="resource"))
    bad = good.copy()
    bad.loc[0, "outcome"] = 1 - bad.loc[0, "outcome"]
    with pytest.raises(ValueError):
        canonicalise(bad)


XES = """<?xml version="1.0" encoding="UTF-8"?>
<log xes.version="1.0" xmlns="http://www.xes-standard.org/">
  <trace>
    <string key="concept:name" value="case B"/>
    <string key="result" value="accepted"/>
    <event>
      <string key="concept:name" value="submit"/>
      <string key="org:resource" value="Ann"/>
      <date key="time:timestamp" value="2024-01-02T09:00:00+01:00"/>
    </event>
    <event>
      <string key="concept:name" value="decide"/>
      <date key="time:timestamp" value="2024-01-02T10:00:00+01:00"/>
    </event>
  </trace>
  <trace>
    <string key="concept:name" value="case A"/>
    <string key="result" value="declined"/>
    <event>
      <string key="concept:name" value="submit"/>
      <string key="org:resource" value="Bob"/>
      <date key="time:timestamp" value="2024-01-01T09:00:00+00:00"/>
    </event>
  </trace>
</log>
"""


def test_load_xes(tmp_path):
    path = tmp_path / "tiny.xes"
    path.write_text(XES)
    log = load_xes(path, outcome_attribute="result", positive_value="accepted")
    assert list(log.columns) == ["case_id", "activity", "resource", "timestamp", "outcome"]
    assert log["case_id"].tolist() == ["case A", "case B", "case B"]
    assert log["activity"].tolist() == ["submit", "submit", "decide"]
    assert log["resource"].tolist() == ["Bob", "Ann", "<missing>"]
    assert log["outcome"].tolist() == [0, 1, 1]
    assert log["timestamp"].iloc[1] == pd.Timestamp("2024-01-02T08:00:00Z")
    assert "outcome" not in load_xes(path).columns
