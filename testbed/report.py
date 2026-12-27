"""Pilot and ceiling-check reports built from the logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from testbed import analysis as an

TEST_TASKS, REPEATS, BUDGET_HOURS = 345, 3, 15


def _loaded(cfg: dict[str, Any], out: Path) -> dict[str, pd.DataFrame]:
    names = [p["name"] for p in cfg["phases"]]
    return {n: an.load(out / n) for n in names if (out / n / "runs.jsonl").exists()}


def ceiling_text(df: pd.DataFrame) -> str:
    g = df[df["router"] == "llm_supervisor"]
    return "\n\n".join([
        f"Runs: {len(g)} on {g['task_id'].nunique()} tasks from {g['task_group'].nunique()} templates.",
        an.routing_share(g), an.summary(g), "Run-to-run agreement:", an.agreement(g),
        "Drift over the phase:", an.drift(g),
    ])


def projection(df: pd.DataFrame) -> str:
    mean = df.groupby("router")["wall_seconds"].mean()
    team = [c for c in mean.index if c != "single_agent"]
    per_repeat = mean[team].sum() * TEST_TASKS / 3600
    rows = [{"condition": c, "s/task": f"{mean[c]:.1f}", f"hours for {TEST_TASKS} tasks x {REPEATS}":
             f"{mean[c] * TEST_TASKS * REPEATS / 3600:.1f}"} for c in mean.index]
    return an.table(rows) + (
        f"\n\nSix router conditions, {TEST_TASKS} tasks, {REPEATS} repeats: {per_repeat * REPEATS:.1f} h; "
        f"one repeat: {per_repeat:.1f} h. Repeats that fit in {BUDGET_HOURS} h: {BUDGET_HOURS / per_repeat:.1f}.")


def pilot_report(cfg: dict[str, Any], out: Path) -> str:
    data = _loaded(cfg, out)
    parts = []
    choice = [n for n in data if n.startswith("choice")]
    for n in choice:
        worker = json.loads((out / n / "manifest.jsonl").open().readline())["worker"]["tag"]
        parts += [f"## Model choice: {worker}", an.summary(data[n]), an.routing_share(data[n]),
                  an.contrasts(data[n], cfg["contrasts"])]
    main = [data[n] for n in data if n not in choice]
    if main:
        df = pd.concat(main, ignore_index=True)
        parts += ["## Ceiling check (llm_supervisor)", ceiling_text(df), "## Headroom", an.summary(df),
                  "Routing share, all LLM routers:", an.routing_share(df),
                  "Paired differences:", an.contrasts(df, cfg["contrasts"]),
                  "Routing accuracy:", an.routing_accuracy(df), "## Projection", projection(df)]
        for n in data:
            if n not in choice:
                parts += [f"## Fairness checks: {n}", an.fairness(data[n]), an.drift(data[n])]
    return "\n\n".join(parts) + "\n"
