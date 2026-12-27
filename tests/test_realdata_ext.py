"""Tests of the extended event logs. The checks on real logs skip when the raw files are absent."""

import gzip
import hashlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eventjepa.realdata import LogSpec, case_spans, labelled_cases, shape_events, strict_split
from eventjepa.realdata_ext import (
    ALL_LOGS, END, NEW_LOGS, NEXT_ACTIVITY, PROCESS_TASKS, RARE, REMAINING_TIME, TOO_SMALL, activity_code, available,
    load, next_activity, no_outcome, pool_rare, prepare, raw_paths, read_raw, registry, remaining_days,
)

ROOT = Path(__file__).resolve().parents[1]
T0 = pd.Timestamp("2024-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
SPLIT_LOGS = [n for n in ALL_LOGS if n != "bpic2018"]  # the strict split is impossible there


@pytest.fixture(scope="module", params=SPLIT_LOGS)
def log(request):
    """One prepared log at a time (pytest groups the tests by log, so memory is freed between)."""
    if not available(request.param):
        pytest.skip("raw data absent")
    return load(request.param)


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = sys.modules[name] = importlib.util.module_from_spec(spec)  # dataclasses need the entry
    spec.loader.exec_module(module)
    return module


def rows(*cases):
    """cases: (name, [(activity, hour), ...]), optionally with a third dict of extra columns."""
    out = []
    for name, events, *extra in cases:
        out += [{"case_id": name, "activity": a, "resource": "x", "timestamp": T0 + h * HOUR, **(extra[0] if extra else {})}
                for a, h in events]
    return pd.DataFrame(out)


# ------------------------------------------------------------------ files


def test_checksums_match():
    s = script("download_data_ext")
    known, seen = s.read_checksums(), 0
    for dataset, items in s.FILES.items():
        for item in items:
            path = s.RAW / dataset / item.name
            if path.exists():
                seen += 1
                assert path.stat().st_size == item.size and s.digest(path, "md5") == item.md5
                assert s.digest(path, "sha256") == known[f"raw/{dataset}/{item.name}"]
    if not seen:
        pytest.skip("raw data absent")


def test_specs_and_downloads_name_the_same_files():
    files = script("download_data_ext").FILES
    assert set(files) == {*NEW_LOGS, "helpdesk"}  # Helpdesk was never obtained, so it has no loader
    for name in NEW_LOGS:
        assert [p.name for p in raw_paths(name)] == [f.name for f in files[name]]


def test_download_refuses_wrong_bytes_and_takes_the_next_route(tmp_path, monkeypatch):
    s = script("download_data_ext")
    monkeypatch.setattr(s, "RAW", tmp_path)
    monkeypatch.setattr(s, "CHECKSUMS", tmp_path / "sums")
    good = b"the log"
    replies = {"figshare": b"<html>504</html>", "4tu": b"x" * 1000, "github": gzip.compress(good)}
    monkeypatch.setattr(
        s.urllib.request, "urlopen", lambda r, timeout: io.BytesIO(next(v for k, v in replies.items() if k in r.full_url))
    )
    item = s.Item("f", 1, len(good), hashlib.md5(good).hexdigest(), copy="f.gz", copy_gzipped=True)
    known = {}
    s.ensure("d", item, known)
    assert (tmp_path / "d" / "f").read_bytes() == good
    assert (tmp_path / "sums").read_text().endswith("  raw/d/f\n") and "public copy" in (tmp_path / "routes_ext.tsv").read_text()
    replies["github"] = gzip.compress(b"another")
    (tmp_path / "d" / "f").unlink()
    with pytest.raises(LookupError):
        s.obtain("d", item)
    assert list((tmp_path / "d").iterdir()) == []


# ------------------------------------------------------------------ tasks, by hand


def test_process_labels_by_hand():
    raw = rows(("b", [("x", 0), ("y", 24), ("x", 24), ("z", 60)]), ("a", [("only", 5)]))
    e = shape_events(raw, LogSpec((), None, (), {}))
    assert e["case_id"].tolist() == ["a", "b", "b", "b", "b"]
    assert next_activity(e).tolist() == [END, "y", "x", "z", END]
    assert remaining_days(e).tolist() == [0.0, 2.5, 1.5, 1.5, 0.0]
    with pytest.raises(ValueError):
        next_activity(e.assign(activity=END))


def test_prefixes_of_the_process_tasks():
    rng = np.random.default_rng(0)
    raw = rows(*[(f"c{i:03d}", [(f"a{rng.integers(4)}", 10 * i + j) for j in range(rng.integers(1, 9))]) for i in range(200)])
    log = prepare(raw, "synthetic", LogSpec((), no_outcome, (), {}))
    assert log.tasks == PROCESS_TASKS and list(log.cut.index) == list(log.y.index)
    sizes = raw.groupby("case_id").size()
    assert log.max_prefix == int(np.floor(np.quantile(sizes[log.split.ids("train")], 0.9)))
    p = log.prefixes(NEXT_ACTIVITY)
    for part in ("train", "val"):
        got = p[p["split"] == part].groupby("case_id").size()
        assert got.equals(sizes[log.split.ids(part)].clip(upper=log.max_prefix).rename_axis("case_id"))


def outcome(raw, name):
    events = shape_events(raw.assign(**{"lifecycle:transition": "complete"}), NEW_LOGS[name])
    y, reveal = NEW_LOGS[name].label(events)
    n = {t: {c: int(((events.case_id == c) & ((events.timestamp < reveal.loc[c, t]) | pd.isna(reveal.loc[c, t]))).sum()) for c in y.index} for t in y}
    return y, n


def test_hospital_labels_by_hand():
    raw = rows(
        ("closed", [("NEW", 0), ("CHANGE DIAGN", 1), ("FIN", 2), ("BILLED", 3)], {"isClosed": True}),
        ("deleted", [("NEW", 0), ("DELETE", 1)], {"isClosed": False}),
        ("again", [("NEW", 0), ("FIN", 1), ("REOPEN", 2), ("FIN", 3)], {"isClosed": True}),
        ("open", [("NEW", 0), ("CHANGE DIAGN", 1)], {"isClosed": False}),
    )
    y, n = outcome(raw, "hospital_billing")
    assert y["not_closed"].dropna().to_dict() == {"closed": 0, "deleted": 1, "again": 0}
    assert y["reopened"].dropna().to_dict() == {"closed": 0, "deleted": 0, "again": 1}
    assert [n["not_closed"][c] for c in ("closed", "deleted", "again")] == [2, 1, 1]
    assert [n["reopened"][c] for c in ("closed", "deleted", "again")] == [4, 2, 2]


def test_bpic2015_labels_by_hand():
    name = {"S": "01_HOOFD_020", "M": "08_AWB45_020_1", "o": "other"}

    def case(c, letters, status="G"):
        r = rows((c, [(name[x], h) for h, x in enumerate(letters)], {"case:caseStatus": status}))
        return r.assign(activityNameEN=r["activity"].map({name["S"]: "send confirmation receipt", name["M"]: "retrieve missing data", "other": "other"}))

    y, n = outcome(pd.concat([case("asked", "oSoM"), case("never", "oSo"), case("vacuous", "oo"), case("open", "oSM", "O")]), "bpic2015")
    assert y["missing_data"].dropna().to_dict() == {"asked": 1, "never": 0, "vacuous": 1}
    assert [n["missing_data"][c] for c in ("asked", "never", "vacuous")] == [3, 3, 2]


def test_bpic2011_labels_by_hand():
    assert activity_code(pd.Series([376400.0, 356133, "378619A"], dtype=object)).tolist() == ["376400", "356133", "378619A"]
    code = {"c": 376400.0, "s": "376480A", "b": "356134", "m": 379414, "r": 356133, "o": 1}
    raw = pd.concat([rows((c, [(x, h) for h, x in enumerate(c)])) for c in ("ocsm", "ocsc", "obs", "osb", "or")])
    raw = raw.assign(**{"Activity code": raw["activity"].map(code).astype(object), "org:group": "g"})
    y, n = outcome(raw, "bpic2011")
    y = y.astype(int)
    assert y["tumor_marker"].to_dict() == {"obs": 0, "ocsc": 0, "ocsm": 1, "or": 0, "osb": 0}
    assert y["cea_followed"].to_dict() == {"obs": 1, "ocsc": 0, "ocsm": 1, "or": 1, "osb": 1}
    assert y["no_biopsy_until_squamous"].to_dict() == {"obs": 0, "ocsc": 1, "ocsm": 1, "or": 0, "osb": 1}
    assert y["big_resection"].to_dict() == {"obs": 0, "ocsc": 0, "ocsm": 0, "or": 1, "osb": 0}
    assert n["tumor_marker"]["ocsm"] == 3 and n["cea_followed"]["ocsc"] == 4 and n["big_resection"]["or"] == 1
    assert n["no_biopsy_until_squamous"] == {"obs": 1, "ocsc": 2, "ocsm": 2, "or": 2, "osb": 1}


def test_rare_classes_are_pooled_before_drawing_labels():
    y = pd.Series(["common"] * 900 + [f"rare{i}" for i in range(100)], index=[f"c{i:04d}" for i in range(1000)])
    pooled = pool_rare(y)
    assert set(pooled) == {"common", RARE}
    assert (y[labelled_cases(pooled, 0.01, 0)] == "common").sum() == 9  # proportional
    assert (y[labelled_cases(y, 0.01, 0)] == "common").sum() <= 1  # what would happen without pooling


# ------------------------------------------------------------------ every real log


def test_splits_do_not_overlap(log):
    split, spans = log.split, case_spans(log.events)
    train, val, test = (split.ids(p) for p in ("train", "val", "test"))
    assert min(len(train), len(val), len(test)) > 0
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert spans.loc[train, "end"].max() < split.val_start == spans.loc[val, "start"].min()
    assert spans.loc[val, "end"].max() < split.test_start
    assert (spans.loc[test, "end"] >= split.test_start).all()
    rules = [k for k in split.info if k.startswith(("removed_", "dropped_"))]
    assert sum(split.info[k] for k in [*rules, "train", "val", "test"]) == split.info["cases_total"]


def test_process_labels_match_a_plain_scan(log):
    e = log.events
    some = e["case_id"].drop_duplicates().sample(300, random_state=0)
    cases = {c: (list(g["activity"]), list(g["timestamp"])) for c, g in e[e["case_id"].isin(some)].groupby("case_id")}
    for task in PROCESS_TASKS:
        p = log.prefixes(task)
        assert not p["y"].isna().any() and not p.duplicated(["case_id", "k"]).any()
        assert p["k"].min() == 1 and p["k"].max() <= log.max_prefix <= 40
        if task == REMAINING_TIME:
            assert (p["y"] >= 0).all()
        for r in p[p["case_id"].isin(some)].itertuples():
            names, times = cases[r.case_id]
            if task == NEXT_ACTIVITY:
                assert r.y == ([*names, END])[r.k]
            else:
                assert r.y == pytest.approx((max(times) - times[r.k - 1]) / pd.Timedelta(days=1), abs=1e-9)
            if r.split == "test":
                assert log.split.test_start <= times[r.k - 1] <= log.split.test_end


def test_label_subsets_are_nested_and_stratified(log):
    for task in log.tasks:
        strata = log.strata(task, "train")
        smaller = set()
        for fraction in (0.01, 0.1, 1.0):
            ids, val = log.labelled(task, fraction, seed=3)
            assert len(ids) == int(np.floor(fraction * len(strata) + 1e-9)) and smaller <= set(ids)
            assert set(val) <= set(log.split.ids("val")) and set(ids) <= set(log.split.ids("train"))
            smaller = set(ids)
            for value, size in strata.value_counts().items():
                assert abs((strata[ids] == value).sum() - len(ids) * size / len(strata)) < strata.nunique()
        assert smaller == set(strata.index)


def test_split_reproduces_the_published_benchmark(log):
    """Weytjens and De Weerdt, Table 3: training, test, and incomplete test cases (short, long)."""
    published = getattr(log.spec, "published_split", ()) or {
        "bpic2012": (7019, 2468, 570, 621), "bpic2017": (21404, 7902, 2040, 1754),
    }.get(log.name)
    if not published:
        pytest.skip("not in the paper's benchmark, or known not to reproduce (domestic, international)")
    i = log.split.info
    assert (i["train_plus_val_pool"], i["test"], i["test_cases_started_before_test_start"],
            i["test_cases_running_past_test_end"]) == published
    original = {"bpic2015": 5643, "bpic2017": 31497, "bpic2012": 12183, "bpic2019": 251465, "bpic2020_prepaid": 2097,
                "bpic2020_payments": 6593, "bpic2020_permits": 7063}[log.name]
    assert i["cases_after_outlier_months"] == original
    if log.name == "bpic2015":  # the paper counts 5,641: two identifiers occur in two municipalities
        inside = log.split.assignment[~log.split.assignment.isin(["removed_starts_too_early", "removed_ends_too_late"])]
        assert inside.index.str.rsplit("-", n=1).str[0].nunique() == 5641


def test_outcome_counts_match_the_benchmark_or_the_known_difference(log):
    """Teinemaa et al., Table 6. BPI 2011: we keep 1,143 cases where the table has 1,140."""
    if log.name not in NEW_LOGS or not log.spec.tasks:
        pytest.skip("no outcome, or tested in test_realdata.py")
    for task, (cases, share) in log.spec.published.items():
        y = log.y[task].dropna()
        assert len(y) == (1143 if log.name == "bpic2011" else cases)
        assert abs(y.mean() - share) <= 0.006
    group = log.events.groupby("case_id")["case:municipality"].first() if log.spec.published_groups else None
    for task, table in (log.spec.published_groups or {}).items():
        y = log.y[task].dropna()
        for number, (cases, share) in table.items():
            mine = y[group.reindex(y.index) == number]
            assert len(mine) == cases and round(mine.mean(), 2) == share


REVEALING = {  # activities, written out again here rather than imported
    ("hospital_billing", "not_closed"): {"FIN", "BILLED", "DELETE"},
    ("hospital_billing", "reopened"): {"REOPEN"},
    ("bpic2015", "missing_data"): {"08_AWB45_020_1"},
    ("bpic2011", "tumor_marker"): {"379414", "378619A"},
    ("bpic2011", "no_biopsy_until_squamous"): {"376480A", "356134"},
    ("bpic2011", "big_resection"): {"356133"},
}


def test_no_prefix_reveals_the_label(log):
    if log.name not in NEW_LOGS or not log.spec.tasks:
        pytest.skip("no outcome, or tested in test_realdata.py")
    assert not {"isClosed", "case:caseStatus"} & set(log.events.columns)
    names = activity_code(log.events["Activity code"]) if log.name == "bpic2011" else log.events["activity"]
    for task in log.y:
        banned = REVEALING.get((log.name, task), set())
        assert banned or task == "cea_followed"  # decided only when the case ends
        first = log.events["timestamp"].where(names.isin(banned)).groupby(log.events["case_id"]).min()
        limit = log.events["case_id"].map(first)
        expected = (limit.isna() | (log.events["timestamp"] < limit)).groupby(log.events["case_id"]).sum()
        labelled = log.y[task].dropna().index
        assert (log.cut.loc[labelled, task] == expected[labelled]).all()


def test_shuffled_training_labels_give_chance_auc(log):
    """Leak check of the pipeline, not a model result: as in test_realdata.py, one random prefix per
    case, training labels shuffled 40 times, mean AUC on validation cases."""
    if log.name not in NEW_LOGS or not log.spec.tasks:
        pytest.skip("no outcome, or tested in test_realdata.py")
    p = log.prefixes(log.spec.tasks[0])
    p = p[p["split"] != "test"].sample(frac=1, random_state=0).groupby("case_id").head(1)
    p = p.groupby("split").head(2000).set_index("case_id")
    if p[p["split"] == "val"]["y"].value_counts().reindex([0, 1], fill_value=0).min() < 10:
        assert log.name in TOO_SMALL
        pytest.skip("too few validation cases of one class for an AUC")
    e = log.events[log.events["case_id"].isin(p.index)]
    e = e[e["k"] <= e["case_id"].map(p["k"])]
    x = pd.crosstab(e["case_id"], e["activity"]).reindex(index=p.index, fill_value=0)
    x = x[sorted(set(x.columns) & set(log.case_events("train")["activity"]))]
    span = e.groupby("case_id")["timestamp"].agg(lambda t: (t.max() - t.min()).total_seconds())
    x = x.assign(length=p["k"], elapsed=np.log1p(span.reindex(p.index))).to_numpy(float)
    train, val = (p["split"].to_numpy() == part for part in ("train", "val"))
    y, rng, scores = p["y"].to_numpy(), np.random.default_rng(0), []
    for _ in range(40):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        model.fit(x[train], rng.permutation(y[train]))
        scores.append(roc_auc_score(y[val], model.predict_proba(x[val])[:, 1]))
    assert abs(np.mean(scores) - 0.5) < 0.05


def test_bpic2018_has_no_strict_split():
    if not available("bpic2018"):
        pytest.skip("raw data absent")
    spans = case_spans(read_raw("bpic2018"))
    assert len(spans) == 43809
    with pytest.raises(ValueError, match="no training cases"):
        strict_split(spans)


def test_registry_lists_present_logs_with_their_tasks():
    r = registry()
    assert set(r) == {n for n in ALL_LOGS if available(n)}
    for name, entry in r.items():
        assert entry["tasks"] == (*ALL_LOGS[name].tasks, *PROCESS_TASKS) and entry["usable"] == (name not in TOO_SMALL)
