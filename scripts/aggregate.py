"""Verdicts for H0 to H5 and the ceiling check, by the rules of PREREGISTRATION.md section 9.

    uv run python scripts/aggregate.py [FOLDER] [--ceiling FILE] [--frozen FILE]

FOLDER (default results/) holds `results*.jsonl`, `runs*.jsonl`, `ceiling_runs.jsonl`,
`frozen.json` and, if needed, `exclusions.jsonl`. The schema is in reports/stats_notes.md. Writes
`summary.md` into FOLDER. Any folder outside results/ is stamped as development data.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eventjepa import stats as S

ROOT = Path(__file__).resolve().parents[1]
STAMP = "DEVELOPMENT DATA, NOT A RESULT"
ALPHA = 0.05
OURS, REFERENCE = "jepa", "llm_supervisor"
H2_COMPARATORS = ("logreg", "gbt", "supervised_transformer", "masked_pretrain")
H2_CONTROLS = ("jepa_random_predictor", "jepa_shuffled_target", "jepa_copy_state")
H2_METRIC = "routing_accuracy_after_first"
LOGS, FRACTIONS, SEEDS, N_TASKS = ("bpic2012", "bpic2017"), (0.01, 0.1), (0, 1, 2, 3, 4), 3
AUC_OURS, AUC_SCRATCH, AUC_METRIC = "jepa_probe", "supervised_scratch", "weighted_prefix_auc"
H5_TRIVIAL = ("markov1_surprise", "mahalanobis", "text_length", "random")
H5_REFERENCE = ("next_step_embedding", "supervised_probe")

SUPPORTED, PARTLY, NOT, INCONCLUSIVE = "supported", "partly supported", "not supported", "inconclusive"
NO_VERDICT = "NO VERDICT"


class Refuse(Exception):
    """Required rows are missing or unusable. Holds one message per problem."""

    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


@dataclass
class Verdict:
    name: str
    verdict: str
    reason: str
    table: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    secondary: list[dict] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass
class Data:
    rows: list[dict] = field(default_factory=list)
    runs: list[dict] = field(default_factory=list)
    ceiling: list[dict] = field(default_factory=list)
    frozen: dict[str, Any] = field(default_factory=dict)
    exclusions: list[dict] = field(default_factory=list)
    ignored: Counter = field(default_factory=Counter)
    n_boot: int = S.N_BOOT

    def need(self, key: str):
        if self.frozen.get(key) is None:
            raise Refuse(f"frozen.json has no `{key}`")
        return self.frozen[key]


# ---------------------------------------------------------------- reading


def read_jsonl(path: Path) -> list[dict]:
    out = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}, line {number}: {error}") from None
            if not isinstance(record, dict):
                raise ValueError(f"{path.name}, line {number}: not an object")
            out.append(record)
    return out


def parse_setting(text: str | None) -> dict[str, str]:
    """`labels=0.1,task=accepted` to a dictionary."""
    return dict(part.strip().split("=", 1) for part in (text or "").split(",") if "=" in part)


def load(folder: Path, ceiling: Path | None = None, frozen: Path | None = None, dev: bool = True) -> Data:
    ceiling, frozen = ceiling or folder / "ceiling_runs.jsonl", frozen or folder / "frozen.json"
    data = Data(
        runs=[r for p in sorted(folder.glob("runs*.jsonl")) for r in read_jsonl(p)],
        ceiling=read_jsonl(ceiling) if ceiling.exists() else [],
        frozen=json.loads(frozen.read_text()) if frozen.exists() else {},
    )
    if (folder / "exclusions.jsonl").exists():
        data.exclusions = read_jsonl(folder / "exclusions.jsonl")
        if any(not e.get("task_id") or not e.get("reason") for e in data.exclusions):
            raise ValueError("exclusions.jsonl: every record needs task_id and reason")
    for path in sorted(folder.glob("results*.jsonl")):
        for row in read_jsonl(path):
            if not row.get("hypothesis"):
                data.ignored["result rows without a `hypothesis` field"] += 1
            elif not dev and row.get("split") != "test":
                data.ignored["result rows whose `split` is not `test`"] += 1
            else:
                data.rows.append({**row, "_set": parse_setting(row.get("setting"))})
    return data


def number(value) -> float | None:
    """A finite number, or None."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return float(value) if ok else None


def index(rows: list[dict], key) -> dict:
    """Rows by key. Two rows with one key, or a missing value, stop the verdict."""
    out, problems = {}, []
    for row in rows:
        k = key(row)
        if k in out:
            problems.append(f"duplicate row {k}")
        elif number(row.get("value")) is None and not row.get("collapsed"):
            problems.append(f"no value in row {k}")
        out[k] = row
    if problems:
        raise Refuse(problems)
    return out


# ---------------------------------------------------------------- formatting


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def points(x: float) -> str:
    return f"{100 * x:+.2f}"


def span(low: float, high: float, scale: float = 1, digits: int = 4) -> str:
    return f"[{scale * low:.{digits}f}, {scale * high:.{digits}f}]"


def p_text(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def markdown(rows: list[dict]) -> str:
    head = list(dict.fromkeys(k for r in rows for k in r))
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(str(r.get(h, "")) for h in head) + " |" for r in rows])


# ---------------------------------------------------------------- testbed runs (ceiling, H1)


def per_task(runs: list[dict], router: str, fields: dict[str, Any], repeats: int | None) -> dict[str, dict]:
    """Repeats averaged within task. `fields` maps a name to a function of a run record."""
    groups, problems = defaultdict(list), []
    seen = Counter(r.get("run_id") for r in runs if r.get("router") == router)
    problems += [f"run_id {k} occurs {v} times" for k, v in seen.items() if v > 1]
    for run in runs:
        if run.get("router") == router:
            groups[run["task_id"]].append(run)
    if not groups:
        raise Refuse(f"no runs with router `{router}`")
    counts = {t: len(g) for t, g in groups.items()}
    repeats = repeats or max(counts.values())
    problems += [f"{router}, task {t}: {c} runs, expected {repeats}" for t, c in counts.items() if c != repeats]
    out = {}
    for task, group in groups.items():
        clusters = {g["task_group"] for g in group}
        if len(clusters) != 1:
            problems.append(f"task {task} has several task_group values")
        values = {name: [f(g) for g in group] for name, f in fields.items()}
        bad = [name for name, v in values.items() if any(x is None for x in v)]
        problems += [f"{router}, task {task}: no {name}" for name in bad]
        if not bad:
            out[task] = {"cluster": min(clusters), **{k: float(np.mean(v)) for k, v in values.items()}}
    if problems:
        raise Refuse(problems)
    return out


def share(top: str, bottom: str):
    def f(run):
        a, b = number(run.get(top)), number(run.get(bottom))
        return a / b if a is not None and b else None

    return f


def ceiling_check(data: Data) -> Verdict:
    """Reported whatever it is. Under 5% of wall-clock time, H1's time criterion is unreachable."""
    if not data.ceiling:
        raise Refuse("no ceiling runs (ceiling_runs.jsonl or --ceiling)")
    tasks = per_task(data.ceiling, REFERENCE, {
        "time": share("routing_seconds", "wall_seconds"), "tokens": share("routing_tokens", "tokens_total")}, None)
    if len(tasks) != data.need("ceiling_tasks"):
        raise Refuse(f"ceiling check: {len(tasks)} tasks, expected {data.need('ceiling_tasks')}")
    clusters = [t["cluster"] for t in tasks.values()]
    table, estimate = [], {}
    for kind in ("time", "tokens"):
        summary = S.routing_share_summary([t[kind] for t in tasks.values()], clusters, data.n_boot)
        for name, i in summary.items():
            estimate[kind, name] = i.estimate
            row = {"share of": kind, "statistic": f"{name} over tasks", "routing share": pct(i.estimate),
                   "95% interval": span(i.low, i.high, 100, 2)}
            if kind == "time":
                row["speed-up bound 1/(1-p)"] = f"{S.speedup_bound(i.estimate):.3f}" if i.estimate < 1 else "none"
            table.append(row)
    mean, median = estimate["time", "mean"], estimate["time", "median"]
    low = min(mean, median) < 0.05
    text = f"routing takes {pct(mean)} (mean) and {pct(median)} (median) of wall-clock time per task"
    verdict = "under 5%: H1's time criterion is unreachable" if low else "at least 5%"
    return Verdict("Ceiling check", verdict, text, table,
                   [f"{len(tasks)} tasks, {len(set(clusters))} templates. Half of the median share is {median / 2:.4f}."],
                   facts={"unreachable": low, "half_median": median / 2})


def h1(data: Data) -> Verdict:
    """Both parts are needed: success non-inferior at 2 points, and lower bound of R at least M."""
    ceiling = ceiling_check(data)
    m, repeats, expected = (data.need(k) for k in ("h1_time_margin", "h1_repeats", "h1_tasks"))
    if number(m) is None or m <= 0:
        raise Refuse("`h1_time_margin` in frozen.json is not a positive number")
    if abs(m - ceiling.facts["half_median"]) > 0.0005 + S.TOL:
        raise Refuse(f"M in frozen.json ({m}) is not half of the median routing share "
                     f"({ceiling.facts['half_median']:.4f}) to three decimals")
    excluded = {e["task_id"] for e in data.exclusions}
    runs = [r for r in data.runs if r.get("task_id") not in excluded]
    fields = {"success": lambda r: float(r["success"]) if isinstance(r.get("success"), bool) else None,
              "seconds": lambda r: number(r.get("wall_seconds"))}
    sides, problems = {}, []
    for router in (OURS, REFERENCE):
        try:
            sides[router] = per_task(runs, router, fields, repeats)
        except Refuse as error:
            problems += error.problems
    if not problems:
        a, b = sides[OURS], sides[REFERENCE]
        problems += [f"task {t} has runs under only one of the two routers" for t in sorted(set(a) ^ set(b))]
        problems += [f"task {t} has different templates" for t in set(a) & set(b) if a[t]["cluster"] != b[t]["cluster"]]
        if len(a) != expected - len(excluded):
            problems.append(f"{len(a)} tasks, expected {expected} less {len(excluded)} excluded")
    if problems:
        raise Refuse(problems)
    units = sorted(a)
    clusters = [a[t]["cluster"] for t in units]
    success = [np.array([s[t]["success"] for t in units]) for s in (a, b)]
    seconds = [np.array([s[t]["seconds"] for t in units]) for s in (a, b)]
    diff = S.paired_cluster_diff(*success, units, clusters, data.n_boot)
    reduction = S.median_time_reduction(*seconds, units, clusters, data.n_boot)
    outcome, met = S.noninferiority(diff.draws, 0.02), S.time_criterion(reduction.lower, m)
    unreachable = ceiling.facts["unreachable"]
    raw = [S.one_sided_p(diff.draws, -0.02), S.one_sided_p(reduction.draws, m, strict=False)]
    adjusted = S.holm(raw)
    time_text = "declared unreachable (ceiling under 5%)" if unreachable else "met" if met else "not met"
    if outcome == "inferior" or unreachable or not met:
        verdict = NOT
    elif outcome == "non-inferior" and (adjusted < ALPHA).all():
        verdict = SUPPORTED
    else:
        verdict = INCONCLUSIVE
    notes = [f"{len(units)} tasks in {len(set(clusters))} templates, {repeats} repeats per task and router.",
             f"Effect size on success (d_z over tasks): {S.paired_effect_size(*success):.3f}."]
    if verdict == INCONCLUSIVE and outcome == "non-inferior":
        notes.append("Both bounds pass, but the Holm correction over the two tests does not. "
                     "Without it the verdict would be: supported.")
    return Verdict(
        "H1", verdict, f"success {outcome} at 2 points; time criterion {time_text}",
        [{"part": "success (points)", "ours": pct(success[0].mean()), "reference": pct(success[1].mean()),
          "estimate": points(diff.estimate), "one-sided 95% lower bound": points(diff.lower),
          "two-sided 95% interval": span(diff.low, diff.high, 100, 2), "threshold": "above -2.00",
          "one-sided p": p_text(raw[0]), "Holm p": p_text(adjusted[0]), "outcome": outcome},
         {"part": "median time (s)", "ours": f"{np.median(seconds[0]):.2f}", "reference": f"{np.median(seconds[1]):.2f}",
          "estimate": f"R = {reduction.estimate:.4f}", "one-sided 95% lower bound": f"{reduction.lower:.4f}",
          "two-sided 95% interval": span(reduction.low, reduction.high), "threshold": f"at least M = {m:g}",
          "one-sided p": p_text(raw[1]), "Holm p": p_text(adjusted[1]), "outcome": time_text}],
        notes,
        [{"analysis": "success at a 5-point margin", "result": S.noninferiority(diff.draws, 0.05)}],
    )


# ---------------------------------------------------------------- H2


def h2_tables(data: Data, setting: str, methods, live: bool = False) -> dict[str, dict]:
    """method -> unit -> (cluster, accuracy averaged over non-void seeds, number of decisions)."""
    keys = {"train", "eval"} if live else {"train"}
    rows = [r for r in data.rows if r["hypothesis"] == "H2" and r.get("metric") == H2_METRIC
            and set(r["_set"]) == keys and r["_set"]["train"] == setting and (not live or r["_set"]["eval"] == "live")]
    seeds, out, problems = data.need("h2_seeds"), {}, []
    for method in methods:
        mine = index([r for r in rows if r["method"] == method], lambda r: (method, setting, r.get("seed"), r.get("unit")))
        found = {k[2] for k in mine}
        if not mine:
            problems.append(f"H2: no rows for `{method}`, train={setting}")
            continue
        if found != {None} and found != set(seeds):
            problems.append(f"H2: `{method}`, train={setting}: seeds {sorted(map(str, found))}, expected {seeds}")
            continue
        units = defaultdict(list)
        for (_, _, _, unit), row in mine.items():
            units[unit].append(row)
        table = {}
        for unit, group in units.items():
            info = {(r.get("cluster"), number(r.get("weight"))) for r in group}
            cluster, weight = next(iter(info))
            if len(group) != len(found) or len(info) != 1 or unit is None or cluster is None or not weight or weight < 0:
                problems.append(f"H2: `{method}`, train={setting}, unit {unit}: seeds missing, or cluster or weight invalid")
                continue
            kept = [r["value"] for r in group if not r.get("collapsed")]
            table[unit] = (cluster, float(np.mean(kept)) if kept else math.nan, weight)
        out[method] = table
    if problems:
        raise Refuse(problems)
    return out


def h2_diff(data: Data, ours: dict, other: dict, label: str) -> S.Interval | None:
    """Difference in the share of acceptable decisions, on identical decisions. None if all seeds are void."""
    if {u: (v[0], v[2]) for u, v in ours.items()} != {u: (v[0], v[2]) for u, v in other.items()}:
        raise Refuse(f"H2: {label}: the two methods were not scored on the same decisions")
    units = sorted(ours)
    if any(math.isnan(t[u][1]) for t in (ours, other) for u in units):
        return None
    values = [[(ours[u][1] - other[u][1]) * ours[u][2], ours[u][2]] for u in units]
    return S.bootstrap_interval(values, [ours[u][0] for u in units], "ratio", data.n_boot)


def accuracy(table: dict) -> float:
    return float(np.average([v[1] for v in table.values()], weights=[v[2] for v in table.values()]))


def h2(data: Data) -> Verdict:
    """Supported if all eight differences are positive with Holm-corrected intervals excluding zero;
    partly supported if this holds in one setting only."""
    tables, problems = {}, []
    for setting in ("all", "8"):
        try:
            tables[setting] = h2_tables(data, setting, (OURS, *H2_COMPARATORS))
            if len(tables[setting][OURS]) != data.need("h2_tasks"):
                problems.append(f"H2: train={setting}: {len(tables[setting][OURS])} tasks, expected {data.need('h2_tasks')}")
        except Refuse as error:
            problems += error.problems
    if problems:
        raise Refuse(problems)
    void = {(r["method"], r["_set"].get("train")) for r in data.rows if r["hypothesis"] == "H2" and r.get("collapsed")}
    cells = []
    for setting, table in tables.items():
        for other in H2_COMPARATORS:
            i = h2_diff(data, table[OURS], table[other], f"{OURS} and {other}, train={setting}")
            bad = bool({(OURS, setting), (other, setting)} & void)
            cells.append((setting, other, i, bad, 1.0 if bad else i.p))
    adjusted = S.holm([c[4] for c in cells])
    passed = {(c[0], c[1]): bool(not c[3] and c[2].estimate > 0 and p < ALPHA) for c, p in zip(cells, adjusted, strict=True)}
    settings = [s for s in ("all", "8") if all(passed[s, o] for o in H2_COMPARATORS)]
    verdict = {2: SUPPORTED, 1: PARTLY, 0: NOT}[len(settings)]
    table = []
    for (setting, other, i, bad, p), q in zip(cells, adjusted, strict=True):
        table.append({
            "training templates": setting, "comparator": other, "ours": pct(accuracy(tables[setting][OURS])),
            "comparator accuracy": pct(accuracy(tables[setting][other])), "difference (points)": points(i.estimate) if i else "none",
            "95% interval, unadjusted": span(i.low, i.high, 100, 2) if i else "none", "p": p_text(p), "Holm p": p_text(q),
            "passes": "VOID run" if bad else "yes" if passed[setting, other] else "no"})
    notes = [f"{len(tables['all'][OURS])} tasks, {len({v[0] for v in tables['all'][OURS].values()})} templates."]
    secondary, beaten, absent = [], [], []
    for setting in ("all", "8"):
        for control in H2_CONTROLS:
            try:
                other = h2_tables(data, setting, (control,))[control]
                i = h2_diff(data, tables[setting][OURS], other, f"{OURS} and {control}, train={setting}")
            except Refuse as error:
                absent += error.problems
                continue
            if i is None:
                absent.append(f"H2: every seed is void: {control} or {OURS}, train={setting}")
                continue
            beaten.append(i.low > 0 and not {(OURS, setting), (control, setting)} & void)
            secondary.append({"analysis": f"control {control}, train={setting}", "difference (points)": points(i.estimate),
                              "95% interval": span(i.low, i.high, 100, 2), "ours beats it": "yes" if beaten[-1] else "no"})
    if absent:
        notes += ["Attribution to learned dynamics cannot be stated, control rows are unusable:", *absent]
    elif all(beaten):
        notes.append("The router beats all three controls in both settings.")
    else:
        notes.append("The router does not beat every control: any gain is not attributed to learned dynamics.")
    for setting in ("4", "16"):
        for method in (OURS, *H2_COMPARATORS):
            try:
                value = pct(accuracy(h2_tables(data, setting, (method,))[method]))
            except Refuse as error:
                notes += error.problems
                continue
            secondary.append({"analysis": f"training curve, train={setting}, {method}", "accuracy": value})
    for method in (OURS, REFERENCE):
        try:
            value = pct(accuracy(h2_tables(data, "all", (method,), live=True)[method]))
            secondary.append({"analysis": f"live confirmation, {method}", "accuracy": value})
        except Refuse:
            notes.append(f"No usable live routing accuracy for `{method}` (train=all,eval=live).")
    names = {"all": "all training templates", "8": "8 training templates"}
    reason = f"{sum(passed.values())} of 8 corrected differences are positive; all four comparators beaten with: " + (
        ", ".join(names[s] for s in settings) or "neither training size")
    return Verdict("H2", verdict, reason, table, notes, secondary)


# ---------------------------------------------------------------- H3, H4


def auc_cells(data: Data, hypothesis: str, logs, threshold: float) -> tuple[list[dict], dict, list[str]]:
    """One cell per log and label fraction: does it pass, with and without the Holm step?"""
    rows = [r for r in data.rows if r["hypothesis"] == hypothesis and r.get("metric") == AUC_METRIC
            and set(r["_set"]) == {"labels", "task"}]
    problems, cells = [], []
    for log in logs:
        for fraction in FRACTIONS:
            means, void, tasks = {}, set(), {}
            for method in (AUC_OURS, AUC_SCRATCH):
                where = f"{hypothesis}: {log}, labels={fraction:g}, `{method}`"
                try:
                    found = index([r for r in rows if r.get("dataset") == log and r["method"] == method
                                   and float(r["_set"]["labels"]) == fraction],
                                  lambda r, w=where: (w, r.get("seed"), r["_set"]["task"]))
                except Refuse as error:
                    problems += error.problems
                    continue
                tasks[method] = {k[2] for k in found}
                extra = {k[1] for k in found} - set(SEEDS)
                if extra:
                    problems.append(f"{where}: seeds outside 0 to 4: {sorted(map(str, extra))}")
                for seed in SEEDS:
                    mine = [r for k, r in found.items() if k[1] == seed]
                    if len(mine) != N_TASKS:
                        problems.append(f"{where}, seed {seed}: {len(mine)} of {N_TASKS} outcome tasks")
                    elif any(r.get("collapsed") for r in mine):
                        void.add(seed)
                    else:
                        means[method, seed] = float(np.mean([r["value"] for r in mine]))
            if len(tasks) == 2 and (tasks[AUC_OURS] != tasks[AUC_SCRATCH] or len(tasks[AUC_OURS]) > N_TASKS):
                problems.append(f"{hypothesis}: {log}, labels={fraction:g}: outcome tasks differ between methods or seeds")
            cells.append({"log": log, "fraction": fraction, "means": means, "void": void})
    if problems:
        raise Refuse(problems)
    for c in cells:
        kept = [s for s in SEEDS if s not in c["void"]]
        c["pair"] = [[c["means"][m, s] for s in kept] for m in (AUC_OURS, AUC_SCRATCH)]
        c["fit"] = S.paired_seed_interval(np.subtract(*c["pair"]), data.n_boot) if len(kept) > 1 else None
        c["p"] = 1.0 if c["void"] else c["fit"].p
    table, passed = [], {}
    for c, q in zip(cells, S.holm([c["p"] for c in cells]), strict=True):
        fit = c["fit"]
        plain = not c["void"] and fit.mean >= threshold - S.TOL and fit.mean > 0 and fit.low > 0
        passed[c["log"], c["fraction"]] = (bool(plain and q < ALPHA), bool(plain))
        row = {"log": c["log"], "labels": f"{c['fraction']:g}"}
        if fit:
            row |= {"ours": f"{np.mean(c['pair'][0]):.4f}", "from scratch": f"{np.mean(c['pair'][1]):.4f}",
                    "mean difference": f"{fit.mean:+.4f}", "sd": f"{fit.sd:.4f}",
                    "95% t-interval": span(fit.low, fit.high), "bootstrap over seeds": span(fit.boot_low, fit.boot_high),
                    "d_z": f"{S.paired_effect_size(*c['pair']):.2f}"}
        row |= {"p": p_text(c["p"]), "Holm p": p_text(q),
                "passes": f"VOID seeds {sorted(c['void'])}" if c["void"] else "yes" if passed[c["log"], c["fraction"]][0] else "no"}
        table.append(row)
    notes = []
    if any(c["void"] for c in cells):
        notes.append("A cell with a void seed has fewer than the five planned pairs and does not pass.")
    return table, passed, notes


def without_holm(verdict: str, plain: str) -> list[str]:
    if plain == verdict:
        return ["The verdict is the same without the Holm step."]
    return [f"The Holm step decides this verdict. With unadjusted intervals alone it would be: {plain}."]


def h3(data: Data) -> Verdict:
    """Supported for a log if at 1% and 10% the mean difference is at least 0.02 and the interval
    excludes zero. Overall: supported on both logs, partly supported on one."""
    table, passed, notes = auc_cells(data, "H3", LOGS, 0.02)
    good = [[log for log in LOGS if all(passed[log, f][i] for f in FRACTIONS)] for i in (0, 1)]
    words = {2: SUPPORTED, 1: PARTLY, 0: NOT}
    verdict = words[len(good[0])]
    notes += without_holm(verdict, words[len(good[1])])
    notes.append("The bootstrap over test cases (secondary) needs per-case predictions and is not computed here.")
    secondary = []
    for log in LOGS:
        for fraction in FRACTIONS:
            secondary += two_level(data, log, fraction, notes)
    return Verdict("H3", verdict, "rule met on: " + (", ".join(good[0]) or "neither primary log"), table, notes, secondary)


def two_level(data: Data, log: str, fraction: float, notes: list[str]) -> list[dict]:
    """Secondary: 5 pretraining seeds by 10 label draws, rows with `draw=` in the setting."""
    where = f"two-level analysis, {log}, labels={fraction:g}"
    rows = [r for r in data.rows if r["hypothesis"] == "H3" and r.get("metric") == AUC_METRIC and r.get("dataset") == log
            and set(r["_set"]) == {"labels", "task", "draw"} and float(r["_set"]["labels"]) == fraction]
    if not rows:
        notes.append(f"Not available: {where} (no rows with `draw=`).")
        return []
    try:
        found = index(rows, lambda r: (r["method"], r.get("seed"), r["_set"]["draw"], r["_set"]["task"]))
    except Refuse as error:
        notes.append(f"Not available: {where} ({error}).")
        return []
    groups = defaultdict(list)
    for (method, seed, draw, _), row in found.items():
        groups[method, seed, draw].append(None if row.get("collapsed") else row["value"])
    draws = sorted({k[2] for k in groups})
    complete = len(draws) == 10 and all(
        len(groups.get((m, s, d), [])) == N_TASKS and None not in groups[m, s, d]
        for m in (AUC_OURS, AUC_SCRATCH) for s in SEEDS for d in draws)
    if not complete:
        notes.append(f"Not available: {where} (needs 5 seeds x 10 draws x 3 outcome tasks for both methods, none void).")
        return []
    diffs = [[np.mean(groups[AUC_OURS, s, d]) - np.mean(groups[AUC_SCRATCH, s, d]) for d in draws] for s in SEEDS]
    i = S.two_level_bootstrap(diffs, data.n_boot)
    return [{"analysis": where, "mean difference": f"{i.estimate:+.4f}", "95% interval": span(i.low, i.high)}]


def h4(data: Data) -> Verdict:
    """Supported if the mean difference is positive with the interval excluding zero at 1% and 10%."""
    table, passed, notes = auc_cells(data, "H4", ("bpic2017",), 0.0)
    verdict, plain = (SUPPORTED if all(v[i] for v in passed.values()) else NOT for i in (0, 1))
    good = [f"{f:g}" for (_, f), v in passed.items() if v[0]]
    return Verdict("H4", verdict, "rule met at label fractions: " + (", ".join(good) or "none"), table,
                   notes + without_holm(verdict, plain))


# ---------------------------------------------------------------- H5


def h5_scores(data: Data, dataset: str, method: str, setting: dict[str, str], metric: str = "failure_score") -> dict:
    """seed -> unit -> row. A method without randomness has the single seed null."""
    where = f"H5: {dataset}, `{method}`, {metric}, " + ",".join(f"{k}={v}" for k, v in setting.items())
    rows = [r for r in data.rows if r["hypothesis"] == "H5" and r.get("dataset") == dataset and r["method"] == method
            and r.get("metric") == metric and r["_set"] == setting]
    if not rows:
        raise Refuse(f"{where}: no rows")
    out = defaultdict(dict)
    for (_, seed, unit), row in index(rows, lambda r: (where, r.get("seed"), r.get("unit"))).items():
        out[seed][unit] = row
    seeds = data.need("h5_seeds")
    if set(out) != {None} and set(out) != set(seeds):
        raise Refuse(f"{where}: seeds {sorted(map(str, out))}, expected {seeds}")
    first = facts(out)
    if any({u: (r.get("cluster"), r.get("outcome")) for u, r in t.items()} != first for t in out.values()):
        raise Refuse(f"{where}: units, tasks or outcomes differ between seeds")
    if any(u is None or c is None or not isinstance(o, bool) for u, (c, o) in first.items()):
        raise Refuse(f"{where}: `unit`, `cluster` or `outcome` missing")
    return dict(out)


def facts(scores: dict) -> dict:
    """unit -> (task, outcome)."""
    return {u: (r.get("cluster"), r.get("outcome")) for u, r in next(iter(scores.values())).items()}


def is_void(scores: dict) -> bool:
    return any(r.get("collapsed") for table in scores.values() for r in table.values())


def wins(scores: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per task with both outcomes: name, pairs won (mean over seeds), pairs. Void seeds are left out."""
    kept = [t for t in scores.values() if not any(r.get("collapsed") for r in t.values())]
    if not kept:
        raise Refuse("H5: every seed is void")
    parts = []
    for table in kept:
        units = sorted(table)
        parts.append(S.task_pairs([table[u]["value"] for u in units], [table[u]["outcome"] for u in units],
                                  [str(table[u]["cluster"]) for u in units]))
    return parts[0][0], np.mean([p[1] for p in parts], axis=0), parts[0][2]


def auroc(data: Data, scores: dict) -> tuple[S.Interval | None, int, int]:
    names, won, pairs = wins(scores)
    if not len(names):
        return None, 0, 0
    return S.bootstrap_interval(np.column_stack([won, pairs]), names, "ratio", data.n_boot), len(names), int(pairs.sum())


def pooled(scores: dict) -> float:
    return float(np.mean([S.pooled_auroc([r["value"] for r in t.values()], [r["outcome"] for r in t.values()])
                          for t in scores.values() if not any(r.get("collapsed") for r in t.values())]))


def h5(data: Data) -> Verdict:
    """Supported if on MAADBench the within-task AUROC interval excludes 0.5, the JEPA score beats the
    trivial baselines, and the scrambled-order control is higher. The testbed and AFTraj can
    downgrade the verdict to partly supported."""
    k = data.need("h5_k")
    if k not in (1, 2, 3, 4):
        raise Refuse(f"`h5_k` is {k}; section 12.1 allows at most 4")
    base = {"k": str(k), "order": "intact"}
    problems, got = [], {}
    wanted = {("main", m): ("maadbench", m, base) for m in ("jepa", *H5_TRIVIAL)} | {
        ("scrambled", "jepa"): ("maadbench", "jepa", {**base, "order": "scrambled"}),
        ("testbed, failed runs", "jepa"): ("testbed", "jepa", base),
        ("testbed, misrouted steps", "jepa"): ("testbed", "jepa", {"order": "intact"}, "misroute_score"),
        ("aftraj, natural failures", "jepa"): ("aftraj", "jepa", {**base, "origin": "natural"}),
        ("aftraj, injected failures", "jepa"): ("aftraj", "jepa", {**base, "origin": "injected"}),
    }
    for key, args in wanted.items():
        try:
            got[key] = h5_scores(data, *args)
        except Refuse as error:
            problems += error.problems
    if not problems:
        reference = facts(got["main", "jepa"])
        if len(reference) != data.need("h5_runs"):
            problems.append(f"H5: maadbench: {len(reference)} runs, expected {data.need('h5_runs')}")
        problems += [f"H5: maadbench: `{m}` ({part}) was not scored on the same runs as `jepa`"
                     for (part, m), t in got.items() if part in ("main", "scrambled") and facts(t) != reference]
        if set(got["main", "jepa"]) != set(got["scrambled", "jepa"]):
            problems.append("H5: maadbench: intact and scrambled scores have different seeds")
    if problems:
        raise Refuse(problems)
    ours = got["main", "jepa"]
    main, n_tasks, n_pairs = auroc(data, ours)
    if main is None:
        raise Refuse("H5: maadbench: no task has both outcomes")
    names, won, pairs = wins(ours)
    void = {(part, m) for (part, m), t in got.items() if is_void(t)}
    table = [{"method": "jepa", "within-task AUROC": f"{main.estimate:.4f}", "95% interval": span(main.low, main.high),
              "mean over tasks (secondary)": f"{np.mean(won / pairs):.4f}", "pooled AUROC (secondary)": f"{pooled(ours):.4f}"}]
    beats, beats_point = [], []
    for m in H5_TRIVIAL:
        i, _, _ = auroc(data, got["main", m])
        gap = S.bootstrap_interval(np.column_stack([won - wins(got["main", m])[1], pairs]), names, "ratio", data.n_boot)
        beats.append(gap.low > 0)
        beats_point.append(gap.estimate > 0)
        table.append({"method": m, "within-task AUROC": f"{i.estimate:.4f}", "95% interval": span(i.low, i.high),
                      "pooled AUROC (secondary)": f"{pooled(got['main', m]):.4f}",
                      "jepa minus this": f"{gap.estimate:+.4f}", "its 95% interval": span(gap.low, gap.high)})
    scrambled = got["scrambled", "jepa"]
    live = [s for s in ours if not any(r.get("collapsed") for t in (ours[s], scrambled[s]) for r in t.values())]
    if not live:
        raise Refuse("H5: every seed is void")
    units = sorted(facts(ours))
    shift = np.mean([[scrambled[s][u]["value"] - ours[s][u]["value"] for u in units] for s in live], axis=0)
    order = S.bootstrap_interval(shift, [str(facts(ours)[u][0]) for u in units], "mean", data.n_boot)
    higher = float(np.mean(shift > 0))
    table.append({"method": "scrambled minus intact score", "jepa minus this": f"{order.estimate:+.4g}",
                  "its 95% interval": f"[{order.low:.4g}, {order.high:.4g}]"})
    checks = {"interval above 0.5": main.low > 0.5, "beats every trivial baseline": all(beats),
              "scrambled order scores higher": order.low > 0, "no void seed": not any(part in ("main", "scrambled") for part, _ in void)}
    secondary, disagree = [], []
    for key in wanted:
        if key[0] in ("main", "scrambled"):
            continue
        try:
            i, tasks, count = auroc(data, got[key])
        except Refuse:
            disagree.append(f"{key[0]} (void)")
            secondary.append({"analysis": key[0], "within-task AUROC": "VOID"})
            continue
        if i is None:
            secondary.append({"analysis": key[0], "within-task AUROC": "not computable: no task has both outcomes"})
            continue
        agrees = i.estimate > 0.5 and key not in void
        disagree += [] if agrees else [key[0]]
        secondary.append({"analysis": key[0], "within-task AUROC": f"{i.estimate:.4f}", "95% interval": span(i.low, i.high),
                          "tasks": tasks, "pairs": count, "agrees (above 0.5)": "yes" if agrees else "no"})
    notes = [f"{len(units)} runs; {n_tasks} tasks with both outcomes, {n_pairs} pairs; k = {k}.",
             f"Scrambling raises the score in {pct(higher)} of runs."]
    notes += [f"VOID seed in {part}, {m}." for part, m in sorted(void)]
    if beats != beats_point and all(beats_point):
        notes.append("The JEPA estimate is above every trivial baseline's, but not every paired interval excludes zero.")
    for m in H5_REFERENCE:
        try:
            other = h5_scores(data, "maadbench", m, base)
        except Refuse as error:
            notes.append(f"Not reported beside the verdict: {error}")
            continue
        if facts(other) != reference:
            notes.append(f"`{m}` was not scored on the same runs and is left out.")
            continue
        i, _, _ = auroc(data, other)
        secondary.append({"analysis": f"maadbench, {m} (reference)", "within-task AUROC": f"{i.estimate:.4f}",
                          "95% interval": span(i.low, i.high)})
    if not all(checks.values()):
        verdict, reason = NOT, "failed: " + ", ".join(c for c, ok in checks.items() if not ok)
    elif disagree:
        verdict, reason = PARTLY, "primary test passed, but these disagree: " + ", ".join(disagree)
    else:
        verdict, reason = SUPPORTED, "primary test passed and no secondary dataset disagrees"
    return Verdict("H5", verdict, reason, table, notes, secondary)


# ---------------------------------------------------------------- H0 and the report


def h0(first: Verdict, second: Verdict) -> Verdict:
    """Retained unless H1 or H2 is supported."""
    supported = [v.name for v in (first, second) if v.verdict == SUPPORTED]
    if supported:
        return Verdict("H0", "not retained", f"{' and '.join(supported)} supported")
    missing = [v.name for v in (first, second) if v.verdict == NO_VERDICT]
    if missing:
        raise Refuse(f"H0 depends on {' and '.join(missing)}, which has no verdict")
    return Verdict("H0", "retained", f"H1 is {first.verdict}, H2 is {second.verdict}")


def attempt(name: str, rule, *args) -> Verdict:
    try:
        return rule(*args)
    except (Refuse, ValueError) as error:  # ValueError: a statistic is undefined on these rows
        return Verdict(name, NO_VERDICT, "required rows are missing or unusable",
                       notes=getattr(error, "problems", [str(error)]))


def verdicts(data: Data) -> dict[str, Verdict]:
    out = {name: attempt(name, rule, data) for name, rule in
           (("Ceiling check", ceiling_check), ("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4), ("H5", h5))}
    first = {"Ceiling check": out.pop("Ceiling check"), "H0": attempt("H0", h0, out["H1"], out["H2"])}
    return first | out


def listing(items: list[str], limit: int = 25) -> str:
    more = [f"- ... and {len(items) - limit} more"] if len(items) > limit else []
    return "\n".join([f"- {i}" for i in items[:limit]] + more)


def render(data: Data, results: dict[str, Verdict], dev: bool) -> str:
    parts = ["# Summary of verdicts"]
    if dev:
        parts.append(f"**{STAMP}**")
    parts += ["Rules: `PREREGISTRATION.md`, section 9. Readings of ambiguous points: `reports/stats_notes.md`. "
              f"Bootstraps use {data.n_boot:,} resamples.",
              "\n".join(f"- **{v.name}: {v.verdict}.** {v.reason[:1].upper()}{v.reason[1:]}." for v in results.values())]
    void = sorted({(str(r["hypothesis"]), str(r.get("dataset")), str(r["method"]), str(r.get("setting")), str(r.get("seed")))
                   for r in data.rows if r.get("collapsed")})
    parts += ["## Void runs and exclusions",
              f"Void (collapsed) runs: {len(void)}.",
              listing(["{}, {}, {}, {}, seed {}".format(*v) for v in void], 200),
              f"Excluded tasks: {len({e['task_id'] for e in data.exclusions})}.",
              listing([f"{e['task_id']}: {e['reason']}" for e in data.exclusions], 200)]
    used = data.rows
    if used:
        commits = sorted({str(r.get("git_commit")) for r in used})
        parts.append(f"Result rows read: {len(used)}, from {len({r.get('config_hash') for r in used})} configurations "
                     f"and commits {', '.join(commits)}.")
        if any(c.endswith("-dirty") or c in ("None", "nogit") for c in commits):
            parts.append("**Warning:** some rows come from uncommitted code or name no commit.")
    parts.append(listing([f"Ignored: {n} {what}" for what, n in data.ignored.items()]))
    for v in results.values():
        parts += [f"## {v.name}: {v.verdict}", v.reason[:1].upper() + v.reason[1:] + "."]
        if v.table:
            parts.append(markdown(v.table))
        parts.append(listing(v.notes))
        if v.secondary:
            parts += ["SECONDARY OR EXPLORATORY, uncorrected. These cannot create support"
                      + ("; the testbed and AFTraj rows can downgrade it:" if v.name == "H5" else ":"), markdown(v.secondary)]
    if dev:
        parts.append(f"**{STAMP}**")
    return "\n\n".join(p for p in parts if p) + "\n"


def aggregate(folder: Path, ceiling: Path | None = None, frozen: Path | None = None,
              results_root: Path = ROOT / "results", n_boot: int = S.N_BOOT) -> dict[str, Verdict]:
    folder = folder.resolve()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    dev = not folder.is_relative_to(results_root.resolve())
    data = load(folder, ceiling, frozen, dev)
    data.n_boot = n_boot
    results = verdicts(data)
    (folder / "summary.md").write_text(render(data, results, dev))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results")
    parser.add_argument("--ceiling", type=Path, help="run records of the ceiling check")
    parser.add_argument("--frozen", type=Path, help="frozen values of section 12")
    args = parser.parse_args()
    for v in aggregate(args.folder, args.ceiling, args.frozen).values():
        print(f"{v.name}: {v.verdict}. {v.reason}")
    print(f"Wrote {args.folder / 'summary.md'}")
