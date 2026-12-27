"""Describe every available event log with all its tasks. No model is fitted.

    uv run python scripts/data_stats_ext.py [dataset ...]

Writes ``data/stats/eventlogs_ext_<dataset>.json`` for every log, old and new, and
``data/processed/<dataset>/`` for the new ones (the old ones belong to ``data_stats.py``). The two
floors (majority class, median of training) are scored on validation cases only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_stats import FRACTIONS, describe, quantiles  # noqa: E402

from eventjepa.realdata import DATA, case_spans, shape_events  # noqa: E402
from eventjepa.realdata_ext import (  # noqa: E402
    ALL_LOGS, END, NEW_LOGS, NEXT_ACTIVITY, PROCESS_TASKS, TOO_SMALL, ExtLog, prepare, read_raw, registry, save,
)

PARTS = ("train", "val", "test")


def tied_share(events) -> float:
    """Share of events with the timestamp of the event before: their order is arbitrary."""
    return round(float((events.groupby("case_id")["timestamp"].diff().dt.total_seconds() == 0).mean()), 4)


def process_task(log: ExtLog, task: str) -> dict:
    p = log.prefixes(task)
    y = {part: p.loc[p["split"] == part, "y"] for part in PARTS}
    out = {"splits": {}}
    for part in PARTS:
        n = int(p.loc[p["split"] == part, "case_id"].nunique())
        out["splits"][part] = {"cases": n, "prefixes": len(y[part])}
        if part != "test":
            out["splits"][part]["label_budget"] = {f"{f:g}": int(f * n + 1e-9) for f in FRACTIONS}
    if task == NEXT_ACTIVITY:
        share = y["train"].value_counts(normalize=True)
        out |= {
            "classes_in_training_with_end": int(y["train"].nunique()),
            "classes_not_in_training": {part: len(set(y[part]) - set(y["train"])) for part in ("val", "test")},
            "majority_class": str(share.index[0]),
            "majority_share_training": round(float(share.iloc[0]), 4),
            "majority_accuracy_validation": round(float((y["val"] == share.index[0]).mean()), 4),
            "end_share_training": round(float(share.get(END, 0)), 4),
        }
    else:
        median = float(y["train"].median())
        out |= {
            "training_days": {"median": round(median, 3), "mean": round(float(y["train"].mean()), 3)},
            "validation_days": {"median": round(float(y["val"].median()), 3), "mean": round(float(y["val"].mean()), 3)},
            "median_floor_mae_training": round(float((y["train"] - median).abs().mean()), 3),
            "median_floor_mae_validation": round(float((y["val"] - median).abs().mean()), 3),
        }
    return out


def whole_log(name: str, raw, reason: str) -> dict:
    """For a log on which the strict split fails."""
    e = shape_events(raw, ALL_LOGS[name])
    spans = case_spans(e)
    return {
        "dataset": name, "cases": len(spans), "events": len(e), "activities": int(e["activity"].nunique()),
        "first_event": e["timestamp"].min().isoformat(), "last_event": e["timestamp"].max().isoformat(),
        "case_length": quantiles(e.groupby("case_id").size()),
        "case_duration_days": quantiles((spans["end"] - spans["start"]).dt.total_seconds() / 86400),
        "events_tied_with_previous": tied_share(e), "usable": False, "split": None, "split_error": reason,
    }


def group_counts(log: ExtLog) -> dict:
    """Outcome counts per municipality, next to the published ones."""
    group = log.events.groupby("case_id")["case:municipality"].first()
    return {
        task: {
            str(g): {"cases": int(y.size), "positive_share": round(float(y.mean()), 4), "published": published[g]}
            for g, y in log.y[task].dropna().groupby(group)
        }
        for task, published in log.spec.published_groups.items()
    }


def stats(name: str) -> dict:
    raw, spec = read_raw(name), ALL_LOGS[name]
    try:
        log = prepare(raw, name, spec)
    except ValueError as error:
        if name not in TOO_SMALL:
            raise
        return whole_log(name, raw, str(error))
    del raw
    if name in NEW_LOGS:
        save(log)
    s = describe(log)
    outcomes = s.pop("tasks")
    source = getattr(spec, "split_source", None)
    if source:
        s["split"]["source"] = source
    if getattr(spec, "published_split", ()):
        s["split"]["published_train_test_short_long"] = spec.published_split
    s |= {"events_tied_with_previous": tied_share(log.events), "usable": name not in TOO_SMALL,
          "max_prefix": log.max_prefix, "outcomes": outcomes}
    if getattr(spec, "published_groups", None):
        s["outcomes_by_municipality"] = group_counts(log)
    return s | {task: process_task(log, task) for task in PROCESS_TASKS}


def show(s: dict) -> None:
    print(f"\n== {s['dataset']}: {s['cases']} cases, {s['events']} events, {s['activities']} activities")
    if s["split"] is None:
        print(f"  no strict split: {s['split_error']}")
        return
    i = s["split"]
    print(f"  split: train {i['train']}, val {i['val']}, test {i['test']}; limit {i['max_days']} days; max prefix {s['max_prefix']}")
    for task, t in {**s["outcomes"], **{k: s[k] for k in PROCESS_TASKS}}.items():
        rest = {k: v for k, v in t.items() if k in ("positive_share", "majority_share_training", "median_floor_mae_validation")}
        cells = [f"{p} {v['cases']}/{v['prefixes']}" for p, v in t["splits"].items()]
        print(f"  {task:<26}{'  '.join(cells)}  1%: {t['splits']['train']['label_budget']['0.01']}  {rest}")


def main(names: list[str]) -> None:
    unknown = set(names) - set(ALL_LOGS)
    if unknown:
        raise SystemExit(f"unknown datasets {sorted(unknown)}; choose from {sorted(ALL_LOGS)}")
    present = registry()
    for name in names or ALL_LOGS:
        if name not in present:
            continue
        s = stats(name)
        (DATA / "stats").mkdir(parents=True, exist_ok=True)
        (DATA / "stats" / f"eventlogs_ext_{name}.json").write_text(json.dumps(s, indent=2) + "\n")
        show(s)
    if missing := [n for n in names or ALL_LOGS if n not in present]:
        raise SystemExit(f"raw files missing for: {', '.join(missing)}")


if __name__ == "__main__":
    main(sys.argv[1:])
