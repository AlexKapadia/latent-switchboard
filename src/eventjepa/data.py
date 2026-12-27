"""Event logs: loading, synthetic generation, temporal split, features.

Canonical frame: one row per event, columns ``case_id`` (str), ``activity`` (str),
``resource`` (str), ``timestamp`` (UTC), and optionally ``outcome`` (0 or 1, the same
value on every row of a case). Rows are ordered by case and then by time; events with
equal timestamps keep their input order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

COLUMNS = ["case_id", "activity", "resource", "timestamp"]
PAD_ID = 0
UNK_ID = 1
MISSING = "<missing>"


def canonicalise(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy with canonical columns and types."""
    absent = [c for c in COLUMNS if c not in df.columns]
    if absent:
        raise ValueError(f"event log lacks columns {absent}")
    keep = COLUMNS + (["outcome"] if "outcome" in df.columns else [])
    out = df[keep].copy()
    if out[["case_id", "timestamp"]].isna().any().any():
        raise ValueError("case_id and timestamp must not be missing")
    for col in ("activity", "resource"):
        out[col] = out[col].astype(object).where(out[col].notna(), MISSING).astype(str)
    out["case_id"] = out["case_id"].astype(str)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values("timestamp", kind="stable").sort_values("case_id", kind="stable")
    if "outcome" in out.columns:
        if (out.groupby("case_id")["outcome"].nunique(dropna=False) > 1).any():
            raise ValueError("outcome must be constant within a case")
        if not out["outcome"].dropna().isin([0, 1]).all():
            raise ValueError("outcome must be 0 or 1")
    return out.reset_index(drop=True)


def make_synthetic_log(
    n_cases: int,
    seed: int,
    n_types: int = 4,
    n_activities: int = 8,
    n_resources: int = 6,
    min_len: int = 8,
    max_len: int = 24,
    period_days: float = 180.0,
    type_strength: float = 0.5,
    outcome_noise: float = 0.1,
    return_types: bool = False,
):
    """Generate a log in which a hidden case type drives everything.

    The type sets the activity Markov chain, the resource choice, the mean gap between
    events and the outcome probability, which rises from ``outcome_noise`` for the first
    type to ``1 - outcome_noise`` for the last. ``type_strength`` in [0, 1] is the weight
    of the type-specific part of the chain and resource choice against a shared part.
    Case length does not depend on the type. The type is not in the returned frame; with
    ``return_types`` the function returns ``(log, types)``, types indexed by case ID.
    """
    rng = np.random.default_rng(seed)
    w = type_strength
    chain = w * rng.dirichlet(np.full(n_activities, 0.3), size=(n_types, n_activities)) + (
        1 - w
    ) * rng.dirichlet(np.full(n_activities, 0.3), size=n_activities)
    staff = w * rng.dirichlet(np.full(n_resources, 0.5), size=n_types) + (1 - w) / n_resources
    gap_hours = rng.permutation(np.geomspace(1.0, 6.0, n_types))
    p_outcome = np.linspace(outcome_noise, 1 - outcome_noise, n_types)

    types = rng.integers(n_types, size=n_cases)
    starts = np.sort(rng.uniform(0, period_days * 86400, size=n_cases))
    outcomes = (rng.random(n_cases) < p_outcome[types]).astype(int)
    epoch = pd.Timestamp("2020-01-01", tz="UTC")
    rows = []
    for i in range(n_cases):
        k, t = types[i], starts[i]
        act = rng.integers(n_activities)
        for step in range(rng.integers(min_len, max_len + 1)):
            if step:
                act = rng.choice(n_activities, p=chain[k, act])
                t += rng.exponential(gap_hours[k] * 3600)
            res = rng.choice(n_resources, p=staff[k])
            rows.append((f"c{i:06d}", f"a{act}", f"r{res}", t, outcomes[i]))
    df = pd.DataFrame(rows, columns=COLUMNS + ["outcome"])
    df["timestamp"] = epoch + pd.to_timedelta((df["timestamp"] * 1000).astype("int64"), unit="ms")
    log = canonicalise(df)
    if return_types:
        return log, pd.Series(types, index=[f"c{i:06d}" for i in range(n_cases)], name="case_type")
    return log


def load_xes(path, outcome_attribute: str | None = None, positive_value=None) -> pd.DataFrame:
    """Read an XES file into the canonical frame.

    ``outcome_attribute`` names a trace attribute (without the ``case:`` prefix pm4py
    adds); the outcome is 1 where it equals ``positive_value``. A missing resource, or a
    log with no resource attribute, becomes ``"<missing>"``.
    """
    import pm4py  # slow import, and prints a banner

    raw = pm4py.read_xes(str(path), return_legacy_log_object=False)
    out = pd.DataFrame(
        {
            "case_id": raw["case:concept:name"],
            "activity": raw["concept:name"],
            "resource": raw["org:resource"] if "org:resource" in raw.columns else MISSING,
            "timestamp": raw["time:timestamp"],
        }
    )
    if outcome_attribute is not None:
        out["outcome"] = (raw[f"case:{outcome_attribute}"] == positive_value).astype(int)
    return canonicalise(out)


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    split_time: pd.Timestamp  # start of the first case after the training period
    n_dropped: int  # training cases removed by strict mode


def temporal_split(
    log: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2, strict: bool = True
) -> Split:
    """Split cases by start time: earliest to train, then validation, then test.

    The split time is the start of the first case that is not in the training period.
    A case that started before it may still be running after it, so its later events (and
    its outcome) would not have been known at that time. Strict mode drops every training
    case with any event after the split time. This favours short cases near the end of the
    training period. It applies to training only: validation cases may overlap the test
    period, and validation is used for model selection.
    """
    if not (0 < train_frac < 1 and 0 <= val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("need train_frac > 0, val_frac >= 0 and train_frac + val_frac < 1")
    span = log.groupby("case_id")["timestamp"].agg(["min", "max"])
    span = span.sort_index().sort_values("min", kind="stable")
    n = len(span)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    if n_train < 1 or n_train + n_val >= n:
        raise ValueError(f"{n} cases are too few for these fractions")
    split_time = span["min"].iloc[n_train]
    train_span = span.iloc[:n_train]
    if strict:
        train_span = train_span[train_span["max"] <= split_time]

    def take(ids):
        return log[log["case_id"].isin(ids)].reset_index(drop=True)

    return Split(
        train=take(train_span.index),
        val=take(span.index[n_train : n_train + n_val]),
        test=take(span.index[n_train + n_val :]),
        split_time=split_time,
        n_dropped=n_train - len(train_span),
    )


def prefix_log(log: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep the first ``k`` events of each case; drop cases with fewer than ``k``."""
    if k < 1:
        raise ValueError("prefix length must be at least 1")
    groups = log.groupby("case_id", sort=False)
    long_enough = groups["case_id"].transform("size") >= k
    return log[long_enough & (groups.cumcount() < k)].reset_index(drop=True)


class Vocabulary:
    """Maps strings to ids. 0 is padding and 1 is the unknown token."""

    def __init__(self, values):
        self.ids = {v: i + 2 for i, v in enumerate(sorted(set(values)))}

    def __len__(self) -> int:
        return len(self.ids) + 2

    def encode(self, values) -> np.ndarray:
        return np.array([self.ids.get(v, UNK_ID) for v in values], dtype=np.int64)


@dataclass
class EncodedCase:
    case_id: str
    activity: np.ndarray  # (n,) int64
    resource: np.ndarray  # (n,) int64
    times: np.ndarray  # (n, 2) float32, standardised log times
    outcome: float  # NaN when unknown

    def __len__(self) -> int:
        return len(self.activity)


def log_times(timestamps: pd.Series) -> np.ndarray:
    """log(1 + seconds) since the previous event and since the case start, per event."""
    secs = (timestamps - timestamps.iloc[0]).dt.total_seconds().to_numpy()
    gaps = np.diff(secs, prepend=secs[0])
    return np.log1p(np.stack([gaps, secs], axis=1))


class Featurizer:
    """Vocabularies and time scaling, all fitted on the training split only."""

    def __init__(self, train_log: pd.DataFrame):
        if train_log.empty:
            raise ValueError("training split is empty")
        self.activities = Vocabulary(train_log["activity"])
        self.resources = Vocabulary(train_log["resource"])
        t = np.concatenate([log_times(g) for _, g in train_log.groupby("case_id")["timestamp"]])
        self.mean = t.mean(axis=0)
        self.std = np.maximum(t.std(axis=0), 1e-6)

    def encode(self, log: pd.DataFrame) -> list[EncodedCase]:
        """Encode each case. The features of an event depend only on it and earlier events."""
        cases = []
        for case_id, g in log.groupby("case_id", sort=True):
            cases.append(
                EncodedCase(
                    case_id=case_id,
                    activity=self.activities.encode(g["activity"]),
                    resource=self.resources.encode(g["resource"]),
                    times=((log_times(g["timestamp"]) - self.mean) / self.std).astype(np.float32),
                    outcome=float(g["outcome"].iloc[0]) if "outcome" in g else float("nan"),
                )
            )
        return cases


def collate(cases: list[EncodedCase], device="cpu", max_len: int | None = None) -> dict:
    """Right-pad cases into tensors, keeping at most the first ``max_len`` events."""
    lengths = [min(len(c), max_len or len(c)) for c in cases]
    b, n = len(cases), max(lengths)
    activity = torch.full((b, n), PAD_ID, dtype=torch.long)
    resource = torch.full((b, n), PAD_ID, dtype=torch.long)
    times = torch.zeros(b, n, 2)
    for i, (c, m) in enumerate(zip(cases, lengths)):
        activity[i, :m] = torch.from_numpy(c.activity[:m])
        resource[i, :m] = torch.from_numpy(c.resource[:m])
        times[i, :m] = torch.from_numpy(c.times[:m])
    batch = {
        "activity": activity,
        "resource": resource,
        "times": times,
        "lengths": torch.tensor(lengths),
    }
    return {k: v.to(device) for k, v in batch.items()}


def valid_mask(lengths: torch.Tensor, n: int) -> torch.Tensor:
    """Boolean (batch, n) mask that is True at real events."""
    return torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]


def outcomes(cases: list[EncodedCase]) -> np.ndarray:
    y = np.array([c.outcome for c in cases])
    if np.isnan(y).any():
        raise ValueError("some cases have no outcome")
    return y.astype(int)
