"""More public event logs, and two label-rich tasks for every log.

Builds on ``realdata`` (same split, same rule for label-revealing events) without changing it.
``registry`` lists every log with its tasks; ``load`` prepares any of them, old or new.

References as in ``realdata``: ``W`` is the split paper and ``W-code`` its notebook
BPIC_scripts.ipynb; ``T`` is the outcome benchmark's paper and ``T-code`` its repository.

Tasks
-----
Outcomes (``log.y``) exist only where T defines them. Every log also has
  next_activity   the activity of the event after the prefix, or ``END`` after the last event;
  remaining_time  days from the last event of the prefix to the last event of the case (W 5.1).
No event reveals these two, so every prefix is usable, up to ``ExtLog.max_prefix``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import realdata
from .realdata import DATA, LogSpec, PreparedLog, first_time, label_fraction
from .xes import read_xes

END = "<end of case>"  # the token that eventlog_experiment.py uses
NEXT_ACTIVITY, REMAINING_TIME = "next_activity", "remaining_time"
PROCESS_TASKS = (NEXT_ACTIVITY, REMAINING_TIME)
MAX_PREFIX = 40
SMALLEST_FRACTION = 0.01
RARE = "<rare>"

# --------------------------------------------------------------------------------------
# Outcome labels. Each function returns (y, reveal) as described in ``realdata``.
# --------------------------------------------------------------------------------------


def no_outcome(events):
    empty = pd.DataFrame(index=pd.Index(events["case_id"].unique(), name="case_id"))
    return empty, empty.copy()


def _cases(events) -> pd.Index:
    return pd.Index(events["case_id"].unique(), name="case_id")


def _positions(events, mask, how: str) -> pd.Series:
    """Per case, the first ("min") or last ("max") position k of the events in ``mask``."""
    return events[mask].groupby("case_id")["k"].agg(how)


def label_hospital_billing(events):
    """T-code preprocess_logs_hospital_billing.py line 78: cases without BILLED, DELETE or FIN are
    dropped as incomplete.

    not_closed (lines 60-61, 135): positive if ``isClosed`` is never true. The script does not
      cut. The log records ``isClosed`` on the first event, already with its final value, so the
      attribute is removed from the prepared events. FIN sets the recorded state to "Closed" (or
      "Empty"), and BILLED and DELETE follow from or replace it, so we cut every case before the
      first of the three. Prefixes are therefore short (median 2 events).
    reopened (lines 47-58, 140): REOPEN occurs. Cut before it, as the script does; a case without
      it has no revealing event.
    """
    done = first_time(events, events["activity"].isin(["BILLED", "DELETE", "FIN"]))
    closed = (events["isClosed"] == True).groupby(events["case_id"]).any()  # noqa: E712 (None occurs)
    reopen = first_time(events, events["activity"] == "REOPEN").reindex(done.index)
    return realdata._frame(_cases(events), {
        "not_closed": (~closed.reindex(done.index), done),
        "reopened": (reopen.notna(), reopen),
    })


def label_bpic2015(events):
    """T section 5.1: G("send confirmation receipt" -> F("retrieve missing data")), on closed cases
    (T-code preprocess_logs_bpic2015.py line 57: caseStatus is "G").

    The labelled files that the script reads are not in the repository, so two readings were
    settled against T Table 6, whose case counts and positive shares are then met in all five
    municipalities: "send confirmation receipt" is the activity 01_HOOFD_020 (other codes carry
    the same English name), and the positive class is the one that SATISFIES the rule. T's
    formula says the opposite (1 if violated); script lines 59-62 mention a label switch.

    T does not cut, since the rule is decided only at the end. In this log, though, every closed
    case with "retrieve missing data" is positive, so we cut before its first occurrence.
    """
    asked = events["activityNameEN"] == "retrieve missing data"
    sent = _positions(events, events["activity"] == "01_HOOFD_020", "max")
    status = events.groupby("case_id")["case:caseStatus"].first()
    kept = status.index[status == "G"]
    satisfied = sent.reindex(kept).isna() | (_positions(events, asked, "max").reindex(kept) > sent.reindex(kept))
    return realdata._frame(_cases(events), {"missing_data": (satisfied, first_time(events, asked))})


def activity_code(values: pd.Series) -> pd.Series:
    """BPI 2011 stores the code as a string, an integer or a float, depending on the event."""
    return values.astype(str).str.replace(r"\.0$", "", regex=True)


def label_bpic2011(events):
    """T section 5.1, four rules on the activity codes of T-code preprocess_logs_bpic2011.py lines
    86-98 (our log lacks their prefix "AC"): 379414 CA-19.9, 378619A CA-125, 356134 biopsies,
    376480A squamous cell carcinoma, 356133 big resection; 376400 is the CEA marker.

    tumor_marker  F(CA-19.9) or F(CA-125): decided by the first of them.
    cea_followed  G(CEA -> F(squamous)): not decided before the case ends, so no cut, as in T.
    no_biopsy_until_squamous  (not biopsies) U squamous: decided by the first of the two.
    big_resection  F(big resection): decided by it.

    Positive means that the rule holds. T's formula says the opposite, but T's Table 6 (shares
    .40, .78, .23, .28) is met only this way round.
    """
    code = activity_code(events["Activity code"])
    cases = _cases(events)

    def first(*codes):
        return _positions(events, code.isin(codes), "min").reindex(cases)

    def when(*codes):
        return first_time(events, code.isin(codes)).reindex(cases)

    def last(c):
        return _positions(events, code == c, "max").reindex(cases)

    squamous, biopsies = first("376480A"), first("356134")
    return realdata._frame(cases, {
        "tumor_marker": (first("379414", "378619A").notna(), when("379414", "378619A")),
        "cea_followed": (last("376400").isna() | (last("376480A") > last("376400")), pd.Series(pd.NaT, cases, dtype="datetime64[ns, UTC]")),
        "no_biopsy_until_squamous": (squamous.notna() & ~(biopsies < squamous), when("376480A", "356134")),
        "big_resection": (first("356133").notna(), when("356133")),
    })


# --------------------------------------------------------------------------------------
# Logs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtSpec(LogSpec):
    # Columns that the labelling needs and that would leak the label: removed after labelling.
    private: tuple[str, ...] = ()
    # One file per municipality: case identifiers get the suffix "-<file number>", because a few
    # occur in two files, and the number is kept as ``case:municipality``.
    numbered_files: bool = False
    split_source: str = "searched"  # "published" when months and duration limit come from W
    published_groups: dict | None = None  # task -> {file number: (cases, positive share)}, T Table 6
    published_split: tuple[int, ...] = ()  # W Table 3: training, test, missing short, missing long


def _bpic2020(file: str, last_month: str, max_days: float | None = None, split: tuple[int, ...] = ()) -> ExtSpec:
    return ExtSpec(
        files=(file,), label=no_outcome, tasks=(), published={}, event_attributes=("org:role",),
        last_month=last_month, max_days=max_days, published_split=split,
        split_source="published" if max_days else "published end month, searched duration limit",
    )


NEW_LOGS: dict[str, ExtSpec] = {
    "hospital_billing": ExtSpec(
        files=("Hospital Billing - Event Log.xes.gz",),
        label=label_hospital_billing,
        tasks=("not_closed", "reopened"),
        published={"not_closed": (77525, 0.10), "reopened": (77525, 0.05)},
        event_attributes=("lifecycle:transition", "isClosed"),
        private=("isClosed",),
    ),
    "bpic2019": ExtSpec(
        files=("BPI_Challenge_2019.xes",), label=no_outcome, tasks=(), published={},
        case_attributes=("Item Type", "Item Category", "Document Type", "Spend area text"),
        first_month="2018-01", last_month="2019-02", max_days=143.33, split_source="published",
        published_split=(84233, 86905, 52676, 46423),
    ),
    "bpic2015": ExtSpec(
        files=tuple(f"BPIC15_{i}.xes" for i in range(1, 6)),
        label=label_bpic2015,
        tasks=("missing_data",),
        published={},
        published_groups={"missing_data": {1: (696, 0.23), 2: (753, 0.19), 3: (1328, 0.20), 4: (577, 0.16), 5: (1051, 0.31)}},
        event_attributes=("lifecycle:transition", "activityNameEN"),
        case_attributes=("Responsible_actor", "SUMleges", "parts", "caseStatus"),
        private=("case:caseStatus",),
        numbered_files=True,
        first_month="2010-10", last_month="2015-03", max_days=302.82, split_source="published",
        published_split=(3311, 1116, 229, 221),
    ),
    # W finds almost no training cases here (Table 3) and publishes no limit in its notebook. We
    # keep its end month and search the limit; see data/README_extended.md.
    "bpic2020_domestic": _bpic2020("DomesticDeclarations.xes.gz", "2019-02"),
    "bpic2020_international": _bpic2020("InternationalDeclarations.xes.gz", "2019-07"),
    "bpic2020_prepaid": _bpic2020("PrepaidTravelCost.xes.gz", "2019-01", 114.26, (1265, 533, 173, 100)),
    "bpic2020_payments": _bpic2020("RequestForPayment.xes.gz", "2018-12", 28.86, (4494, 1293, 135, 171)),
    "bpic2020_permits": _bpic2020("PermitLog.xes.gz", "2019-10", 258.81, (4168, 2679, 1309, 831)),
    "bpic2018": ExtSpec(
        files=("BPI Challenge 2018.xes.gz",), label=no_outcome, tasks=(), published={},
        event_attributes=("lifecycle:transition", "doctype", "subprocess"),
        case_attributes=("year", "department"),
    ),
    "bpic2011": ExtSpec(
        files=("Hospital_log.xes.gz",),
        label=label_bpic2011,
        tasks=("tumor_marker", "cea_followed", "no_biopsy_until_squamous", "big_resection"),
        published={
            "tumor_marker": (1140, 0.40), "cea_followed": (1140, 0.78),
            "no_biopsy_until_squamous": (1121, 0.23), "big_resection": (1140, 0.28),
        },
        event_attributes=("lifecycle:transition", "org:group", "Activity code"),
        case_attributes=("Age", "Diagnosis code", "Treatment code"),
        resource="org:group",
    ),
}
ALL_LOGS: dict[str, LogSpec] = {**realdata.LOGS, **NEW_LOGS}

# The strict split leaves too few training cases for any experiment (13 in BPI 2011) or none (BPI
# 2018, where ``load`` raises). W section 5.7 on two of its own logs: "The (quasi) disappearance
# of the training sets [...] disqualifies them".
TOO_SMALL = ("bpic2018", "bpic2011")


def raw_paths(name: str, data: Path = DATA) -> list[Path]:
    return [data / "raw" / name / f for f in ALL_LOGS[name].files]


def available(name: str, data: Path = DATA) -> bool:
    return all(p.exists() for p in raw_paths(name, data))


def registry(data: Path = DATA) -> dict[str, dict]:
    """Every log whose files are present: its outcome tasks, all its tasks, and whether the strict
    split leaves enough training cases to use it."""
    return {
        name: {"outcomes": spec.tasks, "tasks": (*spec.tasks, *PROCESS_TASKS), "usable": name not in TOO_SMALL}
        for name, spec in ALL_LOGS.items() if available(name, data)
    }


# --------------------------------------------------------------------------------------
# Next activity and remaining time
# --------------------------------------------------------------------------------------


def next_activity(events: pd.DataFrame) -> pd.Series:
    """For the prefix that ends at each row. ``events`` in the order of ``realdata.shape_events``."""
    if (events["activity"] == END).any():
        raise ValueError(f"an activity is called {END!r}")
    return events.groupby("case_id")["activity"].shift(-1).fillna(END)


def remaining_days(events: pd.DataFrame) -> pd.Series:
    end = events.groupby("case_id")["timestamp"].transform("max")
    return (end - events["timestamp"]).dt.total_seconds() / 86400


def pool_rare(labels: pd.Series, smallest: float = SMALLEST_FRACTION) -> pd.Series:
    """Merge classes too small to supply one case at the smallest label fraction. Without this a
    1% subset would consist mostly of the rarest classes, since ``labelled_cases`` takes one
    case of every class first."""
    size = labels.map(labels.value_counts())
    return labels.where(size * smallest >= 1, RARE)


@dataclass
class ExtLog(PreparedLog):
    """A ``PreparedLog`` that also serves the tasks ``next_activity`` and ``remaining_time``."""

    @property
    def tasks(self) -> tuple[str, ...]:
        return (*self.y.columns, *PROCESS_TASKS)

    @property
    def max_prefix(self) -> int:
        """The smaller of 40 and the 90th percentile of case length in training."""
        size = self.case_events("train").groupby("case_id").size()
        return int(min(MAX_PREFIX, np.floor(np.quantile(size, 0.9))))

    def prefixes(self, task: str) -> pd.DataFrame:
        """case_id, k, split, y. For the two process tasks: every prefix up to ``max_prefix`` of
        every case in a split; test prefixes must end inside the test period."""
        if task not in PROCESS_TASKS:
            return super().prefixes(task)
        e = self.events
        part = e["case_id"].map(self.split.assignment)
        keep = part.isin(["train", "val", "test"]) & (e["k"] <= self.max_prefix)
        keep &= (part != "test") | self.split.evaluable(e["timestamp"])
        y = next_activity(e) if task == NEXT_ACTIVITY else remaining_days(e)
        return e.loc[keep, ["case_id", "k"]].assign(split=part[keep], y=y[keep]).reset_index(drop=True)

    def strata(self, task: str, part: str) -> pd.Series:
        """One stratum per case, from which label subsets are drawn.

        Outcome: the label. Next activity: a case has many labels, so its last activity stands for
        it, rare ones pooled. Remaining time: a number, so one stratum (a plain random subset)."""
        if task not in PROCESS_TASKS:
            return self.labels(task, part)
        ids = self.prefixes(task).query("split == @part")["case_id"].unique()
        if task == REMAINING_TIME:
            return pd.Series("", index=ids)
        return pool_rare(self.events.groupby("case_id")["activity"].last().reindex(ids))

    def labelled(self, task: str, fraction: float, seed: int) -> tuple[pd.Index, pd.Index]:
        """Labelled training and validation cases (``realdata.label_fraction``)."""
        return label_fraction(self.strata(task, "train"), self.strata(task, "val"), fraction, seed)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def prepare(raw: pd.DataFrame, name: str, spec: LogSpec) -> ExtLog:
    log = realdata.prepare(raw, name, spec)
    cut = log.cut if len(log.cut.columns) else pd.DataFrame(index=log.y.index)
    events = log.events.drop(columns=list(getattr(spec, "private", ())))
    return ExtLog(log.name, spec, events, log.y, cut, log.split)


def read_raw(name: str, data: Path = DATA, reader: Callable = read_xes) -> pd.DataFrame:
    spec, parts = ALL_LOGS[name], []
    for number, path in enumerate(raw_paths(name, data), 1):
        part = reader(path, spec.event_attributes, spec.case_attributes)
        if getattr(spec, "numbered_files", False):
            part["case_id"] += f"-{number}"
            part["case:municipality"] = number
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def load(name: str, data: Path = DATA) -> ExtLog:
    return prepare(read_raw(name, data), name, ALL_LOGS[name])


save = realdata.save
