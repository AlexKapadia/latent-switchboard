"""Split, label and leakage tests. The same checks run on a synthetic log (always) and on each
real log (when its raw files are present)."""

import functools
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eventjepa.data import Featurizer
from eventjepa.realdata import (
    LOGS, LogSpec, _longest_allowed, available, case_spans, label_bpic2012, label_bpic2017, label_fraction,
    label_sepsis, label_traffic_fines, labelled_cases, load, prepare, raw_paths, shape_events, strict_split,
)

ROOT = Path(__file__).resolve().parents[1]
T0 = pd.Timestamp("2024-01-01", tz="UTC")
DONE = "-COMPLETE"
SYNTHETIC = LogSpec(
    files=(), label=label_bpic2012, tasks=("accepted", "declined", "cancelled"), published={},
    event_attributes=("lifecycle:transition",), lifecycle_in_activity=True,
)


def synthetic_loans(n=600, seed=0) -> pd.DataFrame:
    """A small loan log in the vocabulary of BPI 2012, with ties, early application-level
    outcomes, cancelled offers that are followed by a new one, and unfinished cases."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        t = T0 + pd.Timedelta(days=float(rng.uniform(0, 200)))

        def add(activity, seconds):
            nonlocal t
            t += pd.Timedelta(seconds=float(seconds))
            rows.append((f"c{i:04d}", activity, f"r{rng.integers(5)}", t, "COMPLETE"))

        add("A_SUBMITTED", 0)
        for _ in range(rng.integers(1, 6)):
            add(rng.choice(["W_call", "W_check"]), rng.exponential(86400))
        for _ in range(rng.integers(0, 2)):
            add("O_CREATED", 5)
            add("O_CANCELLED", rng.exponential(86400))
        add("O_CREATED", 5)
        end = rng.choice(["ACCEPTED", "DECLINED", "CANCELLED", "none"], p=[0.4, 0.15, 0.35, 0.1])
        if end != "none":
            stated = "A_APPROVED" if end == "ACCEPTED" else f"A_{end}"
            both = [stated, f"O_{end}"]
            if rng.random() < 0.5:
                both.reverse()
            add(both[0], rng.exponential(5 * 86400))
            add(both[1], rng.choice([0, 0.01]))
            add("W_check", rng.choice([0, 60]))
    return pd.DataFrame(rows, columns=["case_id", "activity", "resource", "timestamp", "lifecycle:transition"])


@functools.lru_cache(maxsize=None)
def get(name):
    return prepare(synthetic_loans(), name, SYNTHETIC) if name == "synthetic" else load(name)


ALL = ["synthetic"] + [
    pytest.param(n, marks=pytest.mark.skipif(not available(n), reason="raw data absent")) for n in LOGS
]
every_log = pytest.mark.parametrize("name", ALL)

# Activities that may never appear in a prefix, written out again here rather than imported.
FORBIDDEN = {
    "bpic2012": {
        a + DONE for a in
        ("O_ACCEPTED", "O_DECLINED", "A_DECLINED", "A_CANCELLED", "A_APPROVED", "A_REGISTERED", "A_ACTIVATED")
    },
    "bpic2017": {"O_Accepted", "O_Refused", "A_Pending", "A_Denied", "A_Cancelled"},
    "sepsis": {
        "return_28d": {"Return ER"},
        "intensive_care": {"Admission IC", "Release A", "Release B", "Release C", "Release D", "Release E"},
        "release_not_a": {"Release A", "Release B", "Release C", "Release D", "Release E"},
    },
    "traffic_fines": {"Payment", "Send for Credit Collection"},
}
FORBIDDEN["synthetic"] = FORBIDDEN["bpic2012"]


@every_log
def test_no_prefix_reveals_the_label(name):
    """Every labelled case: find the revealing event by a plain scan, compare with the cut."""
    log = get(name)
    cases = {c: list(zip(g["activity"], g["timestamp"])) for c, g in log.events.groupby("case_id")}
    for task in log.y:
        banned = FORBIDDEN[name]
        banned = banned[task] if isinstance(banned, dict) else banned
        labelled = log.y[task].dropna().index
        assert len(labelled) > 0
        for case in labelled:
            events = cases[case]
            at = [t for a, t in events if a in banned]
            if name in ("synthetic", "bpic2012", "bpic2017"):  # the label-determining offer event
                at.append([t for a, t in events if a.startswith("O")][-1])
            k = int(log.cut.loc[case, task])
            assert k == sum(t < min(at) for _, t in events) if at else k == len(events)
            assert not banned & {a for a, _ in events[:k]}
        p = log.prefixes(task)
        assert (p["k"] >= 1).all()
        assert (p["k"].to_numpy() <= log.cut[task].reindex(p["case_id"]).to_numpy()).all()


@every_log
def test_splits_do_not_overlap(name):
    log = get(name)
    split, spans = log.split, case_spans(log.events)
    train, val, test = (split.ids(p) for p in ("train", "val", "test"))
    assert min(len(train), len(val), len(test)) > 0
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert spans.loc[train, "end"].max() < split.val_start == spans.loc[val, "start"].min()
    assert spans.loc[val, "end"].max() < split.test_start
    # Test cases may start before the test period (paper, section 5.6). What must hold is that
    # nothing evaluated ends before it, and that every other test case starts inside it.
    early = spans.loc[test, "start"] < split.test_start
    assert early.sum() == split.info["test_cases_started_before_test_start"]
    assert (spans.loc[test, "end"] >= split.test_start).all()
    latest = max(spans.loc[train, "end"].max(), spans.loc[val, "end"].max())
    stamps = log.events.set_index(["case_id", "k"])["timestamp"]
    for task in log.y:
        p = log.prefixes(task)
        assert (p.groupby("case_id")["split"].nunique() == 1).all()
        ends = stamps.loc[pd.MultiIndex.from_frame(p.loc[p["split"] == "test", ["case_id", "k"]])]
        assert (ends > latest).all() and (ends >= split.test_start).all() and (ends <= split.test_end).all()
    with pytest.raises(ValueError):
        log.case_events("test")


@every_log
def test_every_case_is_accounted_for(name):
    info = get(name).split.info
    rules = [k for k in info if k.startswith(("removed_", "dropped_"))]
    assert sum(info[k] for k in [*rules, "train", "val", "test"]) == info["cases_total"]


@every_log
def test_vocabulary_comes_from_training_cases(name):
    log = get(name)
    train = log.case_events("train")
    assert set(train["case_id"]) == set(log.split.ids("train"))
    some = train[train["case_id"].isin(train["case_id"].unique()[:3000])]  # for speed
    f = Featurizer(some)
    assert set(f.activities.ids) <= set(train["activity"]) and set(f.resources.ids) <= set(train["resource"])


@every_log
def test_label_fractions_on_the_split(name):
    log = get(name)
    for task in log.y:
        train, val = log.labels(task, "train"), log.labels(task, "val")
        previous = (set(), set())
        for fraction in (0.01, 0.1, 1.0):
            got = label_fraction(train, val, fraction, seed=3)
            for ids, labels, smaller in zip(got, (train, val), previous):
                assert len(ids) <= fraction * len(labels) + 1e-9
                assert smaller <= set(ids) <= set(labels.index)
            previous = tuple(set(ids) for ids in got)
        assert previous == (set(train.index), set(val.index))


@settings(deadline=None)
@given(st.lists(st.sampled_from([0, 1, 2]), min_size=1, max_size=300), st.integers(0, 50))
def test_labelled_cases_nested_stratified_within_budget(values, seed):
    y = pd.Series(values, index=[f"c{i}" for i in range(len(values))])
    smaller = set()
    for fraction in (0.01, 0.1, 0.5, 1.0):
        ids = labelled_cases(y, fraction, seed)
        assert ids.equals(labelled_cases(y.sample(frac=1, random_state=1), fraction, seed))
        assert len(ids) == int(np.floor(fraction * len(y) + 1e-9))
        assert smaller <= set(ids)
        smaller = set(ids)
        if len(ids) >= y.nunique():
            assert y[ids].nunique() == y.nunique()
        for value, size in y.value_counts().items():
            assert abs((y[ids] == value).sum() - len(ids) * size / len(y)) < y.nunique()


def test_split_rules_by_hand():
    def case(name, start, end):
        return {"case_id": name, "start": T0 + pd.Timedelta(days=start), "end": T0 + pd.Timedelta(days=end)}

    # ten short cases, one long, one that starts in the final window
    rows = [case(f"s{i}", 10 * i, 10 * i + 5) for i in range(10)] + [case("long", 1, 90), case("late", 97, 99)]
    rows += [case("over_val", 45, 54), case("over_test", 65, 74)]
    spans = pd.DataFrame(rows).set_index("case_id")
    s = strict_split(spans, max_days=10)
    got = s.assignment
    assert s.test_end == T0 + pd.Timedelta(days=89)  # last event (day 99) minus the limit
    assert got["long"] == "removed_too_long"
    assert got["late"] == got["s9"] == "removed_starts_in_final_window"
    # 11 cases left, by start: s0-s4, over_val, s5, s6, over_test, s7, s8.
    # The last 20% begin with number int(11 * 0.8) = 8 (from 0), over_test on day 65.
    assert s.test_start == T0 + pd.Timedelta(days=65)
    # s6 started earlier and ends exactly on day 65: not finished before, so a test case
    assert set(s.ids("test")) == {"s6", "over_test", "s7", "s8"}
    assert s.info["test_cases_started_before_test_start"] == 1
    # Finished before: s0-s4, over_val, s5. Validation begins with number int(7 * 0.8) = 5.
    assert s.val_start == T0 + pd.Timedelta(days=45)
    assert set(s.ids("val")) == {"over_val", "s5"}
    assert got["s4"] == "dropped_overlaps_validation"  # ends exactly on day 45
    assert set(s.ids("train")) == {"s0", "s1", "s2", "s3"}
    outside = strict_split(spans, first_month="2024-02", last_month="2024-03", max_days=10).assignment
    assert (outside[["s0", "s3", "long"]] == "removed_starts_too_early").all()
    assert outside["s9"] == "removed_ends_too_late"


def test_duration_search_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(30):
        start = rng.integers(0, 1000, 60)
        end = start + rng.exponential(60, 60).astype(int)
        limit, size = _longest_allowed(start, end, 0.2, 0.1)

        def training_size(d):
            keep = (end - start) <= d
            keep &= start <= end[keep].max() - d
            s = np.sort(start[keep])
            return (end[keep] < s[int(len(s) * 0.8)]).sum() if len(s) else -1

        allowed = [d for d in np.unique(end - start) if ((end - start) > d).sum() <= 6]
        scores = {d: training_size(d) for d in allowed}
        assert size == max(scores.values()) and limit == max(d for d in scores if scores[d] == size)


@pytest.mark.parametrize("name, train, test, short, long", [
    ("bpic2012", 7019, 2468, 570, 621), ("bpic2017", 21404, 7902, 2040, 1754),
])
def test_split_reproduces_the_published_benchmark(name, train, test, short, long):
    """Weytjens and De Weerdt, Table 3: training, test, and incomplete test cases."""
    if not available(name):
        pytest.skip("raw data absent")
    info = get(name).split.info
    assert info["train_plus_val_pool"] == train and info["test"] == test
    assert info["test_cases_started_before_test_start"] == short
    assert info["test_cases_running_past_test_end"] == long


def events_of(*cases):
    """cases: (name, [(activity, hour), ...])"""
    rows = [(c, a, "x", T0 + pd.Timedelta(hours=h)) for c, es in cases for a, h in es]
    return pd.DataFrame(rows, columns=["case_id", "activity", "resource", "timestamp"])


def cuts(raw, spec_name):
    raw = raw.assign(**{"lifecycle:transition": "COMPLETE", "org:group": "g"})
    if "EventOrigin" not in raw:
        raw["EventOrigin"] = np.where(raw["activity"].str.startswith("O_"), "Offer", "Application")
    events = shape_events(raw, LOGS[spec_name])
    y, reveal = LOGS[spec_name].label(events)
    n = pd.DataFrame({
        t: [(events.loc[events.case_id == c, "timestamp"] < reveal.loc[c, t]).sum()
            if pd.notna(reveal.loc[c, t]) else (events.case_id == c).sum() for c in y.index] for t in y
    }, index=y.index)
    return y, n


def test_loan_labels_by_hand():
    raw = events_of(
        ("offer_first", [("A_SUBMITTED", 0), ("O_SENT", 1), ("O_ACCEPTED", 2), ("A_APPROVED", 2)]),
        ("stated_first", [("A_SUBMITTED", 0), ("O_SENT", 1), ("A_CANCELLED", 2), ("O_CANCELLED", 3)]),
        ("second_offer", [("A_SUBMITTED", 0), ("O_CANCELLED", 1), ("O_SENT", 2), ("O_DECLINED", 3)]),
        ("tie", [("A_SUBMITTED", 0), ("W_call", 2), ("O_DECLINED", 2)]),
        ("open", [("A_SUBMITTED", 0), ("O_CANCELLED", 1), ("O_SENT", 2)]),
        ("no_offer", [("A_SUBMITTED", 0), ("A_DECLINED", 1)]),
    )
    y, n = cuts(raw, "bpic2012")
    assert y.loc["offer_first"].tolist() == [1, 0, 0] and n.loc["offer_first", "accepted"] == 2
    assert y.loc["stated_first"].tolist() == [0, 0, 1] and n.loc["stated_first", "cancelled"] == 2
    assert y.loc["second_offer"].tolist() == [0, 1, 0] and n.loc["second_offer", "declined"] == 3
    assert n.loc["tie", "declined"] == 1  # the call shares the time of the label event
    assert y.loc[["open", "no_offer"]].isna().all().all()

    raw = events_of(("c", [("A_Create Application", 0), ("O_Create Offer", 1), ("A_Denied", 2), ("O_Refused", 2)]))
    y, n = cuts(raw, "bpic2017")
    assert y.loc["c"].tolist() == [0, 1, 0] and n.loc["c", "refused"] == 2


def test_robustness_labels_by_hand():
    day = 24
    raw = events_of(
        ("back", [("ER", 0), ("Release A", 1), ("Return ER", 20 * day)]),
        ("back_late", [("ER", 0), ("Release B", 1), ("Return ER", 40 * day)]),
        ("ic", [("ER", 0), ("Admission IC", 1), ("Release A", 2)]),
        ("inside", [("ER", 0), ("CRP", 1)]),
    )
    y, n = cuts(raw, "sepsis")
    assert y["return_28d"].tolist()[:3] == [1, 0, 0] and n["return_28d"].tolist()[:3] == [2, 2, 3]
    assert y["intensive_care"].tolist()[:3] == [0, 0, 1] and n["intensive_care"].tolist()[:3] == [1, 1, 1]
    assert y["release_not_a"].tolist()[:3] == [0, 1, 0] and n["release_not_a"].tolist()[:3] == [1, 1, 2]
    assert y.loc["inside"].isna().all()

    raw = events_of(
        ("paid", [("Create Fine", 0), ("Send Fine", 1), ("Payment", 2)]),
        ("part_paid", [("Create Fine", 0), ("Payment", 1), ("Send for Credit Collection", 2)]),
        ("sent", [("Create Fine", 0), ("Send Fine", 1)]),
        ("appeal", [("Create Fine", 0), ("Send Appeal to Prefecture", 1)]),
    )
    y, n = cuts(raw, "traffic_fines")
    assert y["credit_collection"].dropna().to_dict() == {"appeal": 0, "paid": 0, "part_paid": 1}
    assert n["credit_collection"].to_dict() == {"appeal": 2, "paid": 2, "part_paid": 1, "sent": 2}


@every_log
def test_case_counts_match_the_benchmark_or_the_known_difference(name):
    """Teinemaa et al., Table 6. Exceptions are listed with what we get instead."""
    known = {("sepsis", "return_28d"): 782}
    log = get(name)
    for task, (cases, share) in log.spec.published.items():
        y = log.y[task].dropna()
        assert len(y) == known.get((name, task), cases)
        assert abs(y.mean() - share) <= 0.006


@every_log
def test_shuffled_training_labels_give_chance_auc(name):
    """Pipeline check, not an experiment. One random usable prefix per case, simple counts, labels
    of the training cases shuffled 40 times, scored on validation cases (the test split is
    left alone). Averaging matters: one shuffle gives a random direction, which can line up
    with a real signal by chance."""
    log = get(name)
    task = log.spec.tasks[0]
    p = log.prefixes(task)
    p = p[p["split"] != "test"].sample(frac=1, random_state=0).groupby("case_id").head(1)
    p = p.groupby("split").head(2000).set_index("case_id")
    if p[p["split"] == "val"]["y"].value_counts().min() < 10:
        pytest.skip("too few validation cases of one class for an AUC")
    e = log.events[log.events["case_id"].isin(p.index)]
    e = e[e["k"] <= e["case_id"].map(p["k"])]
    known = sorted(set(log.case_events("train")["activity"]))
    x = pd.crosstab(e["case_id"], e["activity"]).reindex(index=p.index, columns=known, fill_value=0)
    span = e.groupby("case_id")["timestamp"].agg(lambda t: (t.max() - t.min()).total_seconds())
    x = x.assign(length=p["k"], elapsed=np.log1p(span.reindex(p.index))).to_numpy(float)
    train, val = (p["split"] == part for part in ("train", "val"))
    y, rng, scores = p["y"].to_numpy(), np.random.default_rng(0), []
    for _ in range(40):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        model.fit(x[train], rng.permutation(y[train]))
        scores.append(roc_auc_score(y[val], model.predict_proba(x[val])[:, 1]))
    assert abs(np.mean(scores) - 0.5) < 0.05


def download_script():
    spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checksums_match():
    script = download_script()
    known = script.read_checksums()
    present = [(d, f[0]) for d, files in script.FILES.items() for f in files if (script.RAW / d / f[0]).exists()]
    if not present:
        pytest.skip("raw data absent")
    for dataset, name in present:
        assert script.digest(script.RAW / dataset / name, "sha256") == known[f"raw/{dataset}/{name}"]


def test_download_refuses_wrong_bytes(tmp_path, monkeypatch):
    script = download_script()
    monkeypatch.setattr(script, "RAW", tmp_path)
    monkeypatch.setattr(script, "CHECKSUMS", tmp_path / "sums")
    monkeypatch.setattr(script, "fetch", lambda url, part: part.write_bytes(b"<html>504</html>"))
    with pytest.raises(SystemExit, match="deposit publishes"):
        script.ensure("d", "f", 1, 5, "0" * 32, {})
    assert list((tmp_path / "d").iterdir()) == []


def test_specs_and_downloads_name_the_same_files():
    files = download_script().FILES
    for name in LOGS:
        assert [p.name for p in raw_paths(name)] == [f[0] for f in files[name]]
