"""Prepare the event logs and describe them. No model is fitted.

    uv run python scripts/data_stats.py [dataset ...]

For each log: ``data/processed/<dataset>/`` (events and cases), ``data/stats/eventlogs_<dataset>.json``
and a printed table. Logs whose raw files are missing are reported, and make the exit status 1.
"""

from __future__ import annotations

import json
import sys

from eventjepa.realdata import DATA, LOGS, PreparedLog, available, case_spans, load, save, strict_split

QUANTILES = (0, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
FRACTIONS = (0.01, 0.1, 1.0)


def quantiles(values) -> dict:
    return {f"q{int(q * 100)}": round(float(values.quantile(q)), 3) for q in QUANTILES}


def describe(log: PreparedLog) -> dict:
    e, split, spec = log.events, log.split, log.spec
    spans = case_spans(e)
    length = e.groupby("case_id").size()
    searched = strict_split(spans, first_month=spec.first_month, last_month=spec.last_month)
    tasks = {}
    for task in log.y:
        y = log.y[task].dropna()
        cut = log.cut[task].reindex(y.index)
        p = log.prefixes(task)
        splits = {}
        for part in ("train", "val", "test"):
            labels = log.labels(task, part)
            splits[part] = {
                "cases": len(labels),
                "positive_cases": int(labels.sum()),
                "prefixes": int((p["split"] == part).sum()),
                "labelled_cases_without_usable_prefix": int(
                    y.index.isin(split.ids(part)).sum() - len(labels)
                ),
            }
            if part != "test":
                splits[part]["label_budget"] = {f"{f:g}": int(f * len(labels) + 1e-9) for f in FRACTIONS}
        published = spec.published.get(task)
        tasks[task] = {
            "cases": len(y),
            "positive_share": round(float(y.mean()), 4),
            "published_cases_and_share": published,
            "unlabelled_cases": len(log.y) - len(y),
            "cases_without_usable_prefix": int((cut == 0).sum()),
            "usable_events_per_case": quantiles(cut),
            "splits": splits,
        }
    return {
        "dataset": log.name,
        "cases": len(spans),
        "events": len(e),
        "activities": int(e["activity"].nunique()),
        "resources": int(e.loc[e["resource"] != "<missing>", "resource"].nunique()),
        "events_without_resource": int((e["resource"] == "<missing>").sum()),
        "first_event": e["timestamp"].min().isoformat(),
        "last_event": e["timestamp"].max().isoformat(),
        "case_length": quantiles(length),
        "case_duration_days": quantiles((spans["end"] - spans["start"]).dt.total_seconds() / 86400),
        "split": {
            "val_start": split.val_start.isoformat(),
            "test_start": split.test_start.isoformat(),
            "test_end": split.test_end.isoformat(),
            "first_month": spec.first_month,
            "last_month": spec.last_month,
            "max_days": round(split.max_days, 4),
            "max_days_source": "published" if spec.max_days else "searched",
            "max_days_from_search": round(searched.max_days, 4),
            "train_plus_val_pool_from_search": searched.info["train_plus_val_pool"],
            **split.info,
        },
        "tasks": tasks,
    }


def show(s: dict) -> None:
    print(f"\n== {s['dataset']}: {s['cases']} cases, {s['events']} events, {s['activities']} activities, "
          f"{s['resources']} resources, {s['first_event'][:10]} to {s['last_event'][:10]}")
    print("  length  ", s["case_length"])
    print("  days    ", s["case_duration_days"])
    for key, value in s["split"].items():
        print(f"  {key:<38}{value}")
    print(f"  {'task':<20}{'cases':>8}{'share':>8}{'published':>18}   {'split':<6}{'cases':>7}{'pos':>7}{'prefixes':>10}")
    for task, t in s["tasks"].items():
        head = f"  {task:<20}{t['cases']:>8}{t['positive_share']:>8.3f}{str(t['published_cases_and_share']):>18}   "
        for part, v in t["splits"].items():
            print(f"{head}{part:<6}{v['cases']:>7}{v['positive_cases']:>7}{v['prefixes']:>10}")
            head = " " * len(head)


def main(names: list[str]) -> None:
    unknown = set(names) - set(LOGS)
    if unknown:
        raise SystemExit(f"unknown datasets {sorted(unknown)}; choose from {sorted(LOGS)}")
    missing = []
    for name in names or LOGS:
        if not available(name):
            missing.append(name)
            continue
        log = load(name)
        save(log)
        stats = describe(log)
        out = DATA / "stats" / f"eventlogs_{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stats, indent=2) + "\n")
        show(stats)
    if missing:
        raise SystemExit(f"raw files missing for: {', '.join(missing)}")


if __name__ == "__main__":
    main(sys.argv[1:])
