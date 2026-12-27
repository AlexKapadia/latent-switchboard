"""Public event logs: temporal split, label fractions, outcome labels, usable prefixes.

References. ``W`` is Weytjens and De Weerdt 2021 (arXiv:2107.01905v1) and ``W-code`` its
repository (hansweytjens/predictive-process-monitoring-benchmarks, ``create_benchmarks.py``).
``T`` is Teinemaa et al. 2019 (arXiv:1707.06766) and ``T-code`` its repository
(irhete/predictive-monitoring-benchmark, commit 1047d6a).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import canonicalise
from .xes import read_xes

DAY_NS = 86_400 * 10**9
DATA = Path(os.environ.get("EVENTJEPA_DATA", Path(__file__).resolve().parents[2] / "data"))

# --------------------------------------------------------------------------------------
# Temporal split
# --------------------------------------------------------------------------------------


@dataclass
class TemporalSplit:
    """Where every case of a log went.

    ``assignment`` maps each case to ``train``, ``val`` or ``test``, or to the rule that
    removed it. A test case may have started before ``test_start`` (see ``strict_split``), so
    test data must always be taken through ``evaluable``, which works on single prefixes.
    """

    assignment: pd.Series
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    max_days: float
    info: dict = field(default_factory=dict)

    def ids(self, part: str) -> pd.Index:
        return self.assignment.index[self.assignment == part]

    def evaluable(self, prefix_end: pd.Series) -> pd.Series:
        """Which test prefixes count, given the timestamp of each prefix's last event."""
        return (prefix_end >= self.test_start) & (prefix_end <= self.test_end)


def case_spans(events: pd.DataFrame) -> pd.DataFrame:
    return events.groupby("case_id")["timestamp"].agg(start="min", end="max")


def _longest_allowed(start, end, last_share, max_removed) -> tuple[int, int]:
    """Duration limit in ns that gives the largest training set, and that size.

    W section 5.7: "we propose removing up to, but no more than, 5% of the longest-lasting
    cases to find the case duration within the window that corresponds with the largest
    training set (in number of cases)". Every observed duration in that window is tried. On a
    tie the longest limit wins, which removes the fewest cases (the paper names no tie rule).
    """
    order = np.argsort(start, kind="stable")
    start, end = start[order], end[order]
    duration = end - start
    n = len(duration)
    ranked = np.sort(duration)
    # keeping all durations <= ranked[i] removes at most n - 1 - i cases
    window = np.unique(ranked[n - 1 - int(max_removed * n):])
    best, best_size = None, -1
    for limit in window[::-1]:
        keep = duration <= limit
        keep &= start <= end[keep].max() - limit
        s, e = start[keep], end[keep]
        if not len(s):
            continue
        size = int((e < s[int(len(s) * (1 - last_share))]).sum())
        if size > best_size:
            best, best_size = int(limit), size
    if best is None:
        raise ValueError("no duration limit leaves any case")
    return best, best_size


def strict_split(
    spans: pd.DataFrame,
    first_month: str | None = None,
    last_month: str | None = None,
    test_share: float = 0.2,
    val_share: float = 0.2,
    max_removed: float = 0.05,
    max_days: float | None = None,
) -> TemporalSplit:
    """The split of W, in the paper's order, plus a validation set. ``spans``: ``case_spans``.

    1. Chronological outliers (W 5.2, Table 2): cases must start in or after ``first_month``
       and end in or before ``last_month`` ("YYYY-MM", UTC). The paper chose these by eye, so
       they are inputs here, not derived.
    2. Long cases (W 5.7): see ``_longest_allowed``. ``max_days`` overrides the search.
    3. End of the dataset (W 5.3): "To debias the ending of the dataset, we reject all maroon
       cases as well as the (black) prefixes ending in the yellow zone. Cases for which we
       removed the larger (black) prefixes, still remain in the dataset with their shorter
       (grey) prefixes whose targets are known." and "The width of this yellow zone equals the
       duration of the dataset's longest case." So cases that start after
       ``test_end = last timestamp - duration limit`` are removed, and test prefixes that end
       after ``test_end`` are not evaluated. (W-code lines 62-67 and 96.)
    4. Test set (W 5.4): "test sets consist of the last 20% of the datasets' cases
       chronologically". ``test_start`` is the start of the first of them.
    5. Strict split (W 5.5): "only retaining in the training set those cases that are completed
       before the separation time".
    6. Start of the test set (W 5.6): "Of the (red-grey) cases that start before the separation
       time but end after it, we also include in the test set those (grey) prefixes that end
       after the separation time." So the cases that step 5 keeps out of training are test
       cases, evaluated only on prefixes ending at or after ``test_start``.
       (W-code lines 90-101; at-or-after follows the code.)
    7. The start and end of the TRAINING set are left biased. W 5.5: "the training set will
       contain two biased zones (light blue), at its beginning and end. It is left to
       researchers to debias these zones as they see fit. A compelling reason to make this
       imperative is not present."
    8. Validation, ours after W 4.3 ("a validation set of the 20% latest-starting cases in the
       training sets"): the last ``val_share`` of the step 5 cases by start. The strict rule is
       applied again: a training case must end before ``val_start``; cases that overlap it
       are dropped, neither truncated nor moved. No debiasing of the validation set.
    """
    spans = spans.sort_index()
    status = pd.Series("", index=spans.index, dtype=object, name="split")
    start_month = spans["start"].dt.strftime("%Y-%m")
    end_month = spans["end"].dt.strftime("%Y-%m")
    if first_month is not None:
        status[start_month < first_month] = "removed_starts_too_early"
    if last_month is not None:
        status[(end_month > last_month) & (status == "")] = "removed_ends_too_late"
    live = spans[status == ""].sort_values("start", kind="stable")
    n_after_outliers = len(live)

    start = live["start"].astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    end = live["end"].astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    if max_days is None:
        limit, _ = _longest_allowed(start, end, test_share, max_removed)
    else:
        limit = int(round(max_days * DAY_NS))
    long = end - start > limit
    status[live.index[long]] = "removed_too_long"
    live, start, end = live[~long], start[~long], end[~long]

    test_end = int(end.max()) - limit
    late = start > test_end
    status[live.index[late]] = "removed_starts_in_final_window"
    live, start, end = live[~late], start[~late], end[~late]

    test_start = int(start[int(len(start) * (1 - test_share))])
    in_test = end >= test_start
    status[live.index[in_test]] = "test"
    pool, pool_start, pool_end = live[~in_test], start[~in_test], end[~in_test]
    if len(pool) < 2:
        raise ValueError("no training cases finish before the test period")
    first_val = min(int(len(pool) * (1 - val_share)), len(pool) - 1)
    val_start = int(pool_start[first_val])
    is_val = np.arange(len(pool)) >= first_val
    status[pool.index[is_val]] = "val"
    status[pool.index[~is_val & (pool_end < val_start)]] = "train"
    status[pool.index[~is_val & (pool_end >= val_start)]] = "dropped_overlaps_validation"

    def stamp(ns):
        return pd.Timestamp(ns, unit="ns", tz="UTC")

    counts = status.value_counts()
    info = {
        "cases_total": len(spans),
        "cases_after_outlier_months": n_after_outliers,
        **{
            k: int(counts.get(k, 0))
            for k in (
                "removed_starts_too_early", "removed_ends_too_late", "removed_too_long",
                "removed_starts_in_final_window", "dropped_overlaps_validation",
                "train", "val", "test",
            )
        },
        "train_plus_val_pool": len(pool),
        "test_cases_started_before_test_start": int((in_test & (start < test_start)).sum()),
        "test_cases_running_past_test_end": int((in_test & (end > test_end)).sum()),
    }
    return TemporalSplit(status, stamp(val_start), stamp(test_start), stamp(test_end), limit / DAY_NS, info)


# --------------------------------------------------------------------------------------
# Label fractions
# --------------------------------------------------------------------------------------


def labelled_cases(labels: pd.Series, fraction: float, seed: int) -> pd.Index:
    """A labelled subset of cases, given one label per case (indexed by case).

    At most ``floor(fraction * n)`` cases, never more. For one seed the subsets are nested
    across fractions. Stratified: members of each class are shuffled and the one at position r
    (from 0) of n_c gets the key r / n_c; cases are taken in key order. Every class is
    therefore represented once the budget reaches the number of classes, and class counts
    stay within one of proportional. With a budget below the number of classes some class is
    missing: callers must handle that, since adding a label would break the budget.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if labels.isna().any() or not labels.index.is_unique:
        raise ValueError("need exactly one label per case")
    labels = labels.sort_index()  # so that the result does not depend on input order
    rng = np.random.default_rng(seed)
    key = np.empty(len(labels))
    for value in sorted(labels.unique()):
        members = rng.permutation(np.flatnonzero(labels.to_numpy() == value))
        key[members] = np.arange(len(members)) / len(members)
    order = np.lexsort((rng.permutation(len(labels)), key))
    budget = int(np.floor(fraction * len(labels) + 1e-9))
    return labels.index[np.sort(order[:budget])]


def label_fraction(
    train_labels: pd.Series, val_labels: pd.Series, fraction: float, seed: int
) -> tuple[pd.Index, pd.Index]:
    """Labelled training cases, and the same fraction of validation cases for model selection."""
    return labelled_cases(train_labels, fraction, seed), labelled_cases(val_labels, fraction, seed)


# --------------------------------------------------------------------------------------
# Outcome labels and prefix cuts
# --------------------------------------------------------------------------------------
#
# Each labelling function takes the sorted events of a log and returns two frames indexed by
# case, with one column per task:
#   y     1, 0, or NaN where the case has no label for the task;
#   reveal  the time of the first event that reveals the label, NaT if no event does.
# A usable prefix contains only events strictly EARLIER THAN THE TIME of that event. The
# comparison is on time, not position, because events that are logged together often share a
# timestamp and their file order is arbitrary.


def first_time(events: pd.DataFrame, mask: pd.Series) -> pd.Series:
    """Per case, the time of the first event selected by ``mask`` (absent cases are left out)."""
    return events[mask].groupby("case_id")["timestamp"].min()


def _last_offer(events: pd.DataFrame, is_offer: pd.Series, classes: dict[str, str], terminal: set[str]):
    """Loan logs: the last offer event sets the label; ``classes`` maps activity to task.

    ``terminal`` lists the activities that state an outcome of the application or of an offer.
    The label is revealed at the first of them or at the label event, whichever is earlier.
    """
    last = events[is_offer].groupby("case_id").tail(1).set_index("case_id")
    last = last[last["activity"].isin(classes)]
    cases = pd.Index(events["case_id"].unique(), name="case_id")
    y = pd.DataFrame(
        {task: (last["activity"] == a).astype(float).reindex(cases) for a, task in classes.items()}
    )
    stated = first_time(events, events["activity"].isin(terminal))
    reveal = pd.concat([last["timestamp"], stated.reindex(last.index)], axis=1).min(axis=1).reindex(cases)
    return y, pd.DataFrame({task: reveal for task in y})


def label_bpic2012(events):
    """T-code preprocess_logs_bpic2012.py lines 18 (the three classes), 82 (last activity that
    starts with "O"), 86 (other cases dropped), 91 (one task per class).

    The benchmark does not cut before the label event. We do, and also before A_DECLINED,
    A_CANCELLED, A_APPROVED, A_REGISTERED and A_ACTIVATED, which state the outcome of the
    application. In 81 of the 4,685 cases one of them precedes the offer event.
    An O_CANCELLED that is followed by another offer is not a revealing event.
    """
    done = "-COMPLETE"
    classes = {"O_ACCEPTED" + done: "accepted", "O_DECLINED" + done: "declined", "O_CANCELLED" + done: "cancelled"}
    terminal = {
        a + done
        for a in ("A_DECLINED", "A_CANCELLED", "A_APPROVED", "A_REGISTERED", "A_ACTIVATED", "O_ACCEPTED", "O_DECLINED")
    }
    return _last_offer(events, events["activity"].str.startswith("O"), classes, terminal)


def label_bpic2017(events):
    """T-code preprocess_logs_bpic2017.py lines 18 (classes), 85 (last event with EventOrigin
    "Offer"), 89 (other cases dropped), 96 (one task per class). Cut as for BPI 2012."""
    classes = {"O_Accepted": "accepted", "O_Refused": "refused", "O_Cancelled": "cancelled"}
    terminal = {"A_Pending", "A_Denied", "A_Cancelled", "O_Accepted", "O_Refused"}
    return _last_offer(events, events["EventOrigin"] == "Offer", classes, terminal)


def _frame(cases, tasks: dict[str, tuple[pd.Series, pd.Series]]):
    """``tasks`` maps a name to (positive flag per labelled case, reveal times)."""
    y = pd.DataFrame({k: positive.astype(float).reindex(cases) for k, (positive, _) in tasks.items()})
    reveal = pd.DataFrame({k: r.reindex(cases) for k, (_, r) in tasks.items()})
    return y, reveal.where(y.notna())


def label_sepsis(events):
    """T-code preprocess_logs_sepsis_cases.py; T section 5.1 for the meaning of the classes.

    Lines 98-100: cases without a Release event are dropped.
    return_28d (lines 74-86, 134): "Return ER" within 28 days of the event before it. Revealed by
      Return ER; a case without one has no revealing event and keeps its whole trace.
    intensive_care (lines 64-72, 138): "Admission IC" occurs. Revealed by that event or, since
      it never follows a discharge in this log, by the Release event.
    release_not_a: discharged with anything but "Release A". The script (line 142) marks
      Release A as positive, but the paper's text and its positive share of .14 (Table 6)
      mean the opposite; we follow the paper. The script cuts only at Release A, which leaves
      the other release types visible. We cut every case at its Release event.
    """
    cases = pd.Index(events["case_id"].unique(), name="case_id")
    release = events["activity"].str.startswith("Release")
    released = first_time(events, release)
    kept = released.index
    kind = events[release].groupby("case_id")["activity"].first()
    returned = first_time(events, events["activity"] == "Return ER").reindex(kept)
    before = events.groupby("case_id")["timestamp"].shift()
    gap = (events["timestamp"] - before)[events["activity"] == "Return ER"]
    gap = gap.groupby(events["case_id"]).first().reindex(kept)
    care = first_time(events, events["activity"] == "Admission IC").reindex(kept)
    return _frame(cases, {
        "return_28d": (gap <= pd.Timedelta(days=28), returned),
        "intensive_care": (care.notna(), pd.concat([care, released], axis=1).min(axis=1)),
        "release_not_a": (kind != "Release A", released),
    })


def label_traffic_fines(events):
    """T-code preprocess_logs_traffic_fines.py lines 72-74 (cases whose last event is Send Fine
    are dropped as incomplete) and 51-62, 117 (positive: "Send for Credit Collection" occurs).

    The script cuts only positive cases, before that event, so the payment that settles a fine
    stays visible in negative cases. We cut every case before its first Payment or Send for
    Credit Collection. Cutting negatives alone would make a visible payment a sign of a
    positive case. Cases with neither event keep their whole trace.
    """
    cases = pd.Index(events["case_id"].unique(), name="case_id")
    last = events.groupby("case_id")["activity"].last()
    kept = last.index[last != "Send Fine"]
    sent = first_time(events, events["activity"] == "Send for Credit Collection").reindex(kept)
    settled = first_time(events, events["activity"].isin(["Payment", "Send for Credit Collection"]))
    return _frame(cases, {"credit_collection": (sent.notna(), settled)})


# --------------------------------------------------------------------------------------
# Logs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LogSpec:
    files: tuple[str, ...]
    label: Callable
    tasks: tuple[str, ...]
    published: dict  # T Table 6: task -> (cases, positive share)
    event_attributes: tuple[str, ...] = ()
    # Attributes of the application, fixed when the case starts (T-code: static columns).
    case_attributes: tuple[str, ...] = ()
    lifecycle_in_activity: bool = False
    resource: str | None = None  # event attribute to use when org:resource is absent
    # W Table 2 and the parameters in W-code BPIC_scripts.ipynb
    first_month: str | None = None
    last_month: str | None = None
    max_days: float | None = None  # None: searched, see _longest_allowed


LOGS = {
    "bpic2012": LogSpec(
        files=("BPI_Challenge_2012.xes.gz",),
        label=label_bpic2012,
        tasks=("accepted", "declined", "cancelled"),
        published={"accepted": (4685, 0.48), "declined": (4685, 0.17), "cancelled": (4685, 0.35)},
        event_attributes=("lifecycle:transition",),
        case_attributes=("AMOUNT_REQ",),
        # T counts 36 event classes, which is name plus lifecycle
        lifecycle_in_activity=True,
        last_month="2012-02",
        max_days=32.28,
    ),
    "bpic2017": LogSpec(
        files=("BPI Challenge 2017.xes.gz",),
        label=label_bpic2017,
        tasks=("accepted", "refused", "cancelled"),
        published={"accepted": (31413, 0.41), "refused": (31413, 0.12), "cancelled": (31413, 0.47)},
        event_attributes=("lifecycle:transition", "EventOrigin"),
        case_attributes=("ApplicationType", "LoanGoal", "RequestedAmount"),
        last_month="2017-01",
        max_days=47.81,
    ),
    "sepsis": LogSpec(
        files=("Sepsis Cases - Event Log.xes.gz",),
        label=label_sepsis,
        tasks=("return_28d", "intensive_care", "release_not_a"),
        published={"return_28d": (754, 0.14), "intensive_care": (782, 0.14), "release_not_a": (782, 0.14)},
        event_attributes=("lifecycle:transition", "org:group"),
        resource="org:group",
    ),
    "traffic_fines": LogSpec(
        files=("Road_Traffic_Fine_Management_Process.xes.gz",),
        label=label_traffic_fines,
        tasks=("credit_collection",),
        published={"credit_collection": (129615, 0.46)},
        event_attributes=("lifecycle:transition",),
    ),
}


def raw_paths(name: str, data: Path = DATA) -> list[Path]:
    return [data / "raw" / name / f for f in LOGS[name].files]


def available(name: str, data: Path = DATA) -> bool:
    return all(p.exists() for p in raw_paths(name, data))


def shape_events(raw: pd.DataFrame, spec: LogSpec) -> pd.DataFrame:
    """Canonical order and types (as ``data.canonicalise``), keeping the extra columns."""
    raw = raw.copy()
    if spec.lifecycle_in_activity:
        raw["activity"] = raw["activity"] + "-" + raw["lifecycle:transition"]
    if spec.resource is not None:
        raw["resource"] = raw["resource"].where(raw["resource"].notna(), raw[spec.resource])
    out = raw.sort_values("timestamp", kind="stable").sort_values("case_id", kind="stable")
    out = out.reset_index(drop=True)
    out[["case_id", "activity", "resource", "timestamp"]] = canonicalise(raw)
    out["k"] = out.groupby("case_id").cumcount() + 1  # length of the prefix that ends here
    return out


@dataclass
class PreparedLog:
    name: str
    spec: LogSpec
    events: pd.DataFrame  # canonical columns, extra attributes, k
    y: pd.DataFrame  # case x task
    cut: pd.DataFrame  # case x task: number of events before the label is revealed
    split: TemporalSplit

    def prefixes(self, task: str) -> pd.DataFrame:
        """Every usable prefix of every labelled case in a split: case_id, k, split, y.

        k runs from 1 to the cut. Test prefixes are further limited to those that end inside
        the test period (``TemporalSplit.evaluable``).
        """
        e = self.events[["case_id", "k", "timestamp"]]
        part = e["case_id"].map(self.split.assignment)
        y = e["case_id"].map(self.y[task])
        keep = part.isin(["train", "val", "test"]) & y.notna() & (e["k"] <= e["case_id"].map(self.cut[task]))
        keep &= (part != "test") | self.split.evaluable(e["timestamp"])
        out = e.loc[keep, ["case_id", "k"]].assign(split=part[keep], y=y[keep].astype(int))
        return out.reset_index(drop=True)

    def labels(self, task: str, part: str) -> pd.Series:
        """Labels of the cases of one split that have at least one usable prefix.

        The population from which ``label_fraction`` draws."""
        p = self.prefixes(task)
        return p[p["split"] == part].groupby("case_id")["y"].first()

    def case_events(self, part: str) -> pd.DataFrame:
        """Full traces of the cases of ``train`` or ``val``, labelled or not (for pretraining and
        for fitting vocabularies). Refused for ``test``: use ``prefixes``."""
        if part not in ("train", "val"):
            raise ValueError("full traces are only available for train and val")
        return self.events[self.events["case_id"].isin(self.split.ids(part))].reset_index(drop=True)


def prepare(raw: pd.DataFrame, name: str, spec: LogSpec) -> PreparedLog:
    events = shape_events(raw, spec)
    y, reveal = spec.label(events)
    cut = {}
    for task in y:
        limit = events["case_id"].map(reveal[task])
        before = limit.isna() | (events["timestamp"] < limit)
        cut[task] = before.groupby(events["case_id"]).sum().reindex(y.index)
    split = strict_split(
        case_spans(events), first_month=spec.first_month, last_month=spec.last_month, max_days=spec.max_days
    )
    return PreparedLog(name, spec, events, y, pd.DataFrame(cut), split)


def read_raw(name: str, data: Path = DATA) -> pd.DataFrame:
    spec = LOGS[name]
    parts = [read_xes(p, spec.event_attributes, spec.case_attributes) for p in raw_paths(name, data)]
    return pd.concat(parts, ignore_index=True)


def load(name: str, data: Path = DATA) -> PreparedLog:
    return prepare(read_raw(name, data), name, LOGS[name])


def save(log: PreparedLog, data: Path = DATA) -> None:
    """Write ``events.csv.gz`` and ``cases.csv`` to ``data/processed/<name>/``."""
    folder = data / "processed" / log.name
    folder.mkdir(parents=True, exist_ok=True)
    log.events.to_csv(folder / "events.csv.gz", index=False)
    cases = case_spans(log.events).join(log.split.assignment)
    cases = cases.join(log.y.add_prefix("y_")).join(log.cut.add_prefix("usable_events_"))
    cases.to_csv(folder / "cases.csv")
