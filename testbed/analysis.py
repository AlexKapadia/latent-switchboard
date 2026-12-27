"""Tables from run logs. Intervals are 95% percentile bootstraps that resample task templates."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from eventjepa.router import FINISH

BOOT = 10_000


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def _step_accuracy(route: list[str], needed: list[str]) -> tuple[int, int]:
    """A step is right if it picks a needed specialist not yet visited, or FINISH once all were."""
    left, right = set(needed), 0
    for choice in route:
        right += (not left) if choice == FINISH else choice in left
        left.discard(choice)
    return right, len(route)


def _carry_in(calls: list[dict]) -> tuple[int, float]:
    """Cached tokens on each role's first call of a run, i.e. left over from earlier runs, and the
    seconds they would have cost at this run's own prefill rate."""
    seen, tokens = set(), 0
    fresh = sum(c["tokens_in"] - (c["cached_tokens"] or 0) for c in calls)
    seconds = sum(c["prefill_s"] for c in calls)
    for c in calls:
        if c["role"] not in seen:
            tokens += c["cached_tokens"] or 0
            seen.add(c["role"])
    return tokens, tokens * seconds / fresh if fresh else 0.0


def load(folder: Path) -> pd.DataFrame:
    runs = pd.DataFrame(_lines(folder / "runs.jsonl"))
    details = pd.DataFrame(_lines(folder / "details.jsonl")).drop_duplicates("run_id", keep="last")
    df = runs.merge(details, on="run_id", validate="one_to_one").sort_values("order").reset_index(drop=True)
    df["success"] = df["success"].astype(float)
    df["time_share"] = df["routing_seconds"] / df["wall_seconds"]
    df["token_share"] = df["routing_tokens"] / df["tokens_total"].clip(lower=1)
    df["turns"] = [sum(c != FINISH for c in r) for r in df["route"]]
    df["failed_llm"] = df["errors"].map(len) > 0
    for kind, column in (("oracle", "oracle"), ("declared", "declared_domains")):
        pairs = [_step_accuracy(r, n) for r, n in zip(df["route"], df[column], strict=True)]
        df[f"steps_right_{kind}"], df["route_steps"] = zip(*pairs, strict=True)
        df[f"task_right_{kind}"] = [
            float({c for c in r if c != FINISH} == set(n)) for r, n in zip(df["route"], df[column], strict=True)]
    carry = [_carry_in(c) for c in df["llm"]]
    df["carry_tokens"], df["carry_seconds"] = zip(*carry, strict=True)
    df["load_seconds"] = [sum(c["load_s"] for c in calls) for calls in df["llm"]]
    df["prefill_seconds"] = [sum(c["prefill_s"] for c in calls) for calls in df["llm"]]
    df["decode_seconds"] = [sum(c["decode_s"] for c in calls) for calls in df["llm"]]
    df["decode_rate"] = [sum(c["tokens_out"] for c in calls) / max(1e-9, sum(c["decode_s"] for c in calls)) for calls in df["llm"]]
    return df


def boot(df: pd.DataFrame, stat: Callable[[np.ndarray], np.ndarray], columns: list[str], seed: int = 0):
    """(estimate, low, high). `stat` maps per-template sums, shape (..., k + 1), to the statistic;
    the last column is the number of rows."""
    grouped = df.assign(_n=1.0).groupby("task_group")[[*columns, "_n"]].sum().to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(grouped), (BOOT, len(grouped)))
    draws = stat(grouped[idx].sum(axis=1))
    return (float(stat(grouped.sum(axis=0))), *np.nanpercentile(draws, [2.5, 97.5]).tolist())


def mean_ci(df: pd.DataFrame, column: str):
    return boot(df, lambda s: s[..., 0] / s[..., 1], [column])


def ratio_ci(df: pd.DataFrame, top: str, bottom: str):
    return boot(df, lambda s: s[..., 0] / s[..., 1], [top, bottom])


def median_ci(df: pd.DataFrame, column: str, seed: int = 0):
    parts = [g[column].to_numpy() for _, g in df.groupby("task_group")]
    rng = np.random.default_rng(seed)
    draws = [np.median(np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])) for _ in range(2000)]
    return (float(df[column].median()), *np.percentile(draws, [2.5, 97.5]).tolist())


def fmt(ci, scale: float = 100, digits: int = 1, unit: str = "%") -> str:
    a, b, c = (scale * x for x in ci)
    return f"{a:.{digits}f}{unit} [{b:.{digits}f}, {c:.{digits}f}]"


def table(rows: list[dict]) -> str:
    if not rows:
        return "(no runs yet)"
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(r.get(h, "")) for h in head) + " |" for r in rows]
    return "\n".join(lines)


def summary(df: pd.DataFrame) -> str:
    """One row per condition: outcome and cost."""
    rows = []
    for name, g in df.groupby("router", sort=False):
        act = g[g["needs_action"]]
        rows.append({
            "condition": name, "runs": len(g), "success": fmt(mean_ci(g, "success")),
            "success, action needed": fmt(mean_ci(act, "success")),
            "success, no action": f"{g[~g['needs_action']]['success'].mean() * 100:.0f}% (n={int((~g['needs_action']).sum())})",
            "side effects": f"{g['side_effects'].mean() * 100:.0f}%",
            "s/task mean": fmt(mean_ci(g, "wall_seconds"), 1, 1, ""),
            "median": f"{g['wall_seconds'].median():.1f}", "p95": f"{g['wall_seconds'].quantile(0.95):.1f}",
            "turns": f"{g['turns'].mean():.2f}", "tokens/task": f"{g['tokens_total'].mean():.0f}",
            "server errors": int(g["failed_llm"].sum()), "at step cap": int((g["stopped"] == "step_cap").sum()),
        })
    order = df["router"].unique().tolist()
    return table(sorted(rows, key=lambda r: order.index(r["condition"])))


def routing_share(df: pd.DataFrame) -> str:
    rows = []
    for name, g in df[df["router"].str.startswith("llm_")].groupby("router", sort=False):
        for label, share, top, bottom in (("time", "time_share", "routing_seconds", "wall_seconds"),
                                          ("tokens", "token_share", "routing_tokens", "tokens_total")):
            rows.append({"condition": name, "share of": label, "mean over runs": fmt(mean_ci(g, share)),
                         "median over runs": fmt(median_ci(g, share)), "pooled (sum/sum)": fmt(ratio_ci(g, top, bottom))})
    return table(rows)


def routing_accuracy(df: pd.DataFrame) -> str:
    rows = []
    for name, g in df[df["router"] != "single_agent"].groupby("router", sort=False):
        rows.append({"condition": name, **{
            f"{unit} vs {kind}": fmt(ratio_ci(g, f"steps_right_{kind}", "route_steps") if unit == "steps"
                                     else mean_ci(g, f"task_right_{kind}"))
            for kind in ("oracle", "declared") for unit in ("steps", "tasks")},
            "fallbacks": int(g["fallbacks"].sum())})
    return table(rows)


def contrasts(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> str:
    """Paired differences a - b per task (repeats averaged first)."""
    rows = []
    for a, b in pairs:
        row = {"contrast": f"{a} - {b}"}
        for column, scale, unit in (("success", 100, " pts"), ("wall_seconds", 1, " s")):
            wide = df[df["router"].isin([a, b])].pivot_table(
                index=["task_group", "task_id"], columns="router", values=column, aggfunc="mean")
            if a not in wide or b not in wide:
                break
            diff = (wide[a] - wide[b]).dropna().rename("d").reset_index()
            row[column] = fmt(mean_ci(diff, "d"), scale, 1, unit)
        else:
            rows.append(row)
    return table(rows) if rows else "(no contrast available)"


def agreement(df: pd.DataFrame, condition: str = "llm_supervisor") -> str:
    g = df[df["router"] == condition]
    a, b = (g[g["repeat"] == r].set_index("task_id") for r in (0, 1))
    both = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    if both.empty:
        return "(no repeated runs)"
    same = lambda c: (both[f"{c}_a"] == both[f"{c}_b"]).mean() * 100  # noqa: E731
    ratio = (both["wall_seconds_a"] - both["wall_seconds_b"]).abs() / both[["wall_seconds_a", "wall_seconds_b"]].mean(axis=1)
    return table([{
        "pairs": len(both), "same outcome": f"{same('success'):.0f}%", "same route": f"{same('route'):.0f}%",
        "same executed calls": f"{same('actions'):.0f}%",
        "success r0 / r1": f"{both['success_a'].mean() * 100:.0f}% / {both['success_b'].mean() * 100:.0f}%",
        "median abs. time difference": f"{ratio.median() * 100:.0f}%",
    }])


def fairness(df: pd.DataFrame) -> str:
    """Things that could favour one arm: prompt cache carried in, position in the run, load, speed."""
    rows = []
    for name, g in df.groupby("router", sort=False):
        rows.append({"condition": name, "cached tokens carried in": f"{g['carry_tokens'].mean():.0f}",
                     "worth about (s)": f"{g['carry_seconds'].mean():.1f}", "mean position": f"{g['order'].mean():.0f}",
                     "load average": f"{g['loadavg'].mean():.1f}", "decode tok/s": f"{g['decode_rate'].median():.0f}",
                     "runs with a model load": int((g["load_seconds"] > 1).sum())})
    return table(rows)


def drift(df: pd.DataFrame) -> str:
    quarter = pd.qcut(df["order"], 4, labels=["1st", "2nd", "3rd", "4th"])
    return table([{"quarter of phase": q, "decode tok/s (median)": f"{g['decode_rate'].median():.1f}",
                   "s/task (mean)": f"{g['wall_seconds'].mean():.1f}", "load average": f"{g['loadavg'].mean():.1f}"}
                  for q, g in df.groupby(quarter, observed=True)])
