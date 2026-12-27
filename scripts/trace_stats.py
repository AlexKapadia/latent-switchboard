"""Convert the downloaded trace datasets and compute the descriptive statistics.

    uv run python scripts/trace_stats.py            # every dataset that has been downloaded
    uv run python scripts/trace_stats.py aftraj     # one dataset

Writes data/processed/traces/<dataset>/{runs,steps}.jsonl and data/stats/traces_<dataset>.json.
Nothing is trained; the next-agent figures are counting baselines on public data.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from eventjepa.traces import (
    MAGENTIC_ORCHESTRATOR, NON_AGENTS, RAW_DIR, ROOT, SOURCES, Converted, convert, iter_raw, write_processed,
)

STATS_DIR = ROOT / "data" / "stats"
QUANTILES = (0, 5, 25, 50, 75, 95, 100)
PREFIXES = (3, 4, 5, 6, 8, 10)

# Figures from literature/topics/t7_traces.md, matched to paths in the statistics.
REVIEWER = {
    "maadbench": {
        "runs": 5200, "successful": 1473, "failed": 3727,
        "tasks.units_run_at_three_temperatures": 1600, "tasks.with_mixed_outcomes": 337,
        "tasks.within_task_pairs": 674, "failure_auroc.fewer_steps.within_task": 0.78,
        "failure_auroc.more_puzzles.pooled": 0.75, "failure_auroc.more_puzzles.within_task": 0.50,
    },
    "aftraj": {
        "runs": 2272, "successful": 1158, "failed": 1114, "failed_natural": 386, "failed_injected": 728,
        "tasks.shared_by_natural_failures_and_successes": 7,
        "fewer_steps_auroc_injected_vs_safe.math": 0.80, "fewer_steps_auroc_injected_vs_safe.coding": 0.70,
        "fewer_steps_auroc_injected_vs_safe.agentic": 0.74,
        "next_agent.math handoffs.runs": 741, "next_agent.math handoffs.majority": 0.987,
        "next_agent.math handoffs.markov1": 1.000, "next_agent.coding handoffs.runs": 512,
        "next_agent.coding handoffs.majority": 1.000, "next_agent.coding handoffs.markov1": 1.000,
        "next_agent.agentic handoffs.runs": 585, "next_agent.agentic handoffs.majority": 0.379,
        "next_agent.agentic handoffs.markov1": 0.742,
    },
    "whowhen": {
        "runs": 184, "systems.whowhen/captain-agent.runs": 126, "systems.whowhen/magentic-one.runs": 58,
        "tasks.shared_by_both_subsets": 45, "orchestrator_choices.total": 689,
        "orchestrator_choices.WebSurfer": 602, "next_agent.magentic-one orchestrator choice.runs": 54,
        "next_agent.magentic-one orchestrator choice.majority": 0.864,
        "next_agent.magentic-one orchestrator choice.markov1": 0.881,
    },
    "mast": {"runs": 195},
}


def describe(data: list[Converted]) -> dict:
    lengths = [run["n_steps"] for run, _ in data]
    agents = Counter(s["agent"] for _, steps in data for s in steps)
    outcomes = Counter((run["success"], run["failure_origin"]) for run, _ in data)
    known = [run["success"] for run, _ in data if run["success"] is not None]
    return {
        "runs": len(data),
        "steps": sum(lengths),
        "steps_per_run_quantiles": {str(q): float(np.percentile(lengths, q)) for q in QUANTILES},
        "agents": dict(sorted(agents.items(), key=lambda kv: (-kv[1], kv[0]))),
        "n_agents": len(set(agents) - NON_AGENTS),
        "successful": sum(known) if known else None,
        "failed": len(known) - sum(known) if known else None,
        "success_share": round(sum(known) / len(known), 4) if known else None,
        "failed_natural": outcomes[False, "natural"] if known else None,
        "failed_injected": outcomes[False, "injected"] if known else None,
        "n_tasks": len({run["task_id"] for run, _ in data}),
        "n_task_groups": len({run["task_group"] for run, _ in data}),
        "action_types": dict(sorted(Counter(s["action_type"] for _, steps in data for s in steps).items())),
    }


def failure_auroc(runs: list[dict], score: dict[str, float]) -> dict:
    """AUROC of ``score`` for failure, ties counting one half.

    Pooled: every (failed, successful) pair of runs. Within task: only pairs with the same
    ``task_id``; every such pair counts once, so a unit with one failure and two successes
    gives two pairs. The task-averaged variant gives every mixed unit equal weight.
    """
    by_task = defaultdict(list)
    for run in runs:
        by_task[run["task_id"]].append(run)
    wins, per_task = [], []
    for task in sorted(by_task):
        bad = [score[r["run_id"]] for r in by_task[task] if not r["success"]]
        good = [score[r["run_id"]] for r in by_task[task] if r["success"]]
        cell = [1.0 if b > g else 0.5 if b == g else 0.0 for b in bad for g in good]
        if cell:
            wins += cell
            per_task.append(float(np.mean(cell)))
    failed = [not r["success"] for r in runs]
    return {
        "pooled": round(float(roc_auc_score(failed, [score[r["run_id"]] for r in runs])), 4),
        "within_task": round(float(np.mean(wins)), 4) if wins else None,
        "within_task_averaged_over_tasks": round(float(np.mean(per_task)), 4) if wins else None,
        "within_task_tied_pairs": sum(w == 0.5 for w in wins),
        "within_task_pairs": len(wins),
    }


def next_agent(sequences: list[tuple[str, list[str]]]) -> dict | None:
    """Top-1 accuracy of the next element given the current one, 5 folds split by task group.

    Both baselines are scored on the same transitions, so the first element of a sequence is
    never a target and sequences shorter than two are left out. Ties go to the alphabetically
    first agent; an unseen current agent falls back to the majority class.
    """
    usable = [(group, seq) for group, seq in sequences if len(seq) > 1]
    groups = [group for group, _ in usable]
    if len(set(groups)) < 5:
        return None

    def top(counts: Counter) -> str:
        return min(counts, key=lambda a: (-counts[a], a))

    hits, total, fold_scores = np.zeros(2), 0, []
    for train, test in GroupKFold(5).split(usable, groups=groups):
        overall, given = Counter(), defaultdict(Counter)
        for i in train:
            for a, b in pairwise(usable[i][1]):
                overall[b] += 1
                given[a][b] += 1
        majority = top(overall)
        markov = {a: top(c) for a, c in given.items()}
        pairs = [p for i in test for p in pairwise(usable[i][1])]
        fold = np.array([sum(b == majority for _, b in pairs), sum(b == markov.get(a, majority) for a, b in pairs)])
        hits += fold
        total += len(pairs)
        fold_scores.append((fold / len(pairs)).tolist())
    sd = np.std(fold_scores, axis=0, ddof=1)
    return {
        "runs": len(usable), "transitions": total, "majority": round(hits[0] / total, 4),
        "markov1": round(hits[1] / total, 4), "majority_fold_sd": round(sd[0], 4), "markov1_fold_sd": round(sd[1], 4),
    }


def acting(steps: list[dict]) -> list[str]:
    return [s["agent"] for s in steps if s["agent"] not in NON_AGENTS]


def collapse(seq: list[str]) -> list[str]:
    """Drop immediate repeats, so that only changes of agent (handoffs) remain."""
    return [a for i, a in enumerate(seq) if i == 0 or a != seq[i - 1]]


def next_agent_tables(data: list[Converted]) -> dict:
    out = {}
    for system in sorted({run["system"] for run, _ in data}):
        name = system.split("/", 1)[1]
        part = [(run["task_group"], acting(steps)) for run, steps in data if run["system"] == system]
        out[f"{name} all steps"] = next_agent(part)
        out[f"{name} handoffs"] = next_agent([(g, collapse(seq)) for g, seq in part])
    return out


def linked_rooms(problems: dict[str, set[str]]) -> list[set[str]]:
    """Rooms joined directly or through other rooms by a shared clue problem."""
    sets: list[set[str]] = []
    for used_in in problems.values():
        touching = [s for s in sets if s & used_in]
        sets = [s for s in sets if not s & used_in] + [used_in.union(*touching)]
    return sets


def maadbench(data: list[Converted]) -> dict:
    runs = [run for run, _ in data]
    notes = {run["run_id"]: json.loads(run["notes"]) for run in runs}
    units = defaultdict(list)
    for run in runs:
        units[run["task_id"]].append(run)
    mixed = [u for u in units.values() if len({r["success"] for r in u}) == 2]
    repeated = {u for u, rs in units.items() if len(rs) > 1}
    n_steps = {run["run_id"]: -run["n_steps"] for run in runs}
    source_steps = {r: n_steps[r] - notes[r]["dropped_placeholder_tool_calls"] for r in n_steps}
    agent_steps = {run["run_id"]: -sum(s["action_type"] != "tool_call" for s in steps) for run, steps in data}
    puzzles = {run["run_id"]: notes[run["run_id"]]["n_puzzles"] for run in runs}

    # Evidence for the task definition, read from the raw files: does every run of a room start
    # from the same puzzles and first prompt, and do different rooms reuse clue problems? The
    # distractors stored under ``room`` are not compared: they differ between runs although the
    # first prompts are identical, so they are not the initial ones.
    rooms, problems = defaultdict(set), defaultdict(set)
    for raw, _ in iter_raw("maadbench"):
        room = f"{raw['config']['benchmark']['clue_domain']}/{raw['room']['room_id']}"
        puzzles_seen = [(p["clue"]["hint"], p["clue"]["problem"], p["item"]["desc"]) for p in raw["room"]["puzzles"]]
        rooms[room].add(json.dumps([puzzles_seen, raw["trace"][0]["input"]]))
        for p in raw["room"]["puzzles"]:
            problems[p["clue"]["problem_id"]].add(room)
    linked = linked_rooms(problems)

    # Calls that timed out returned nothing usable: a fault of the service, not of the agents.
    timed_out = {run["run_id"] for run, steps in data if any(s["status"] == "error" and s["tool_name"] is None
                                                             and s["action_type"] == "message" for s in steps)}
    clean = [r for r in runs if r["run_id"] not in timed_out]
    clean_auroc = failure_auroc(clean, n_steps)
    placeholders = [r for r in runs if notes[r["run_id"]]["dropped_placeholder_tool_calls"]]
    by_model = {}
    for model in sorted({r["worker_model"] for r in runs}):
        mine = [r for r in runs if r["worker_model"] == model]
        by_model[model] = {"runs": len(mine), "successful": sum(r["success"] for r in mine),
                           "mixed_units": sum(u[0]["worker_model"] == model for u in mixed),
                           "runs_with_a_timed_out_call": sum(r["run_id"] in timed_out for r in mine),
                           "failed_runs_with_a_timed_out_call": sum(
                               r["run_id"] in timed_out and not r["success"] for r in mine)}
    by_temperature = {}
    for t in sorted({n["temperature"] for n in notes.values()}):
        inside = [r for u in mixed for r in u if notes[r["run_id"]]["temperature"] == t]
        by_temperature[str(t)] = {"runs_in_mixed_units": len(inside), "successful": sum(r["success"] for r in inside)}
    survival = {}
    for k in PREFIXES:
        kept = [(b, g) for u in mixed for b in u for g in u
                if not b["success"] and g["success"] and min(b["n_steps"], g["n_steps"]) > k]
        survival[str(k)] = {"pairs": len(kept), "tasks": len({b["task_id"] for b, _ in kept})}
    return {
        "tasks": {
            "definition": "clue domain x room x model x tool condition; repeats differ in temperature",
            "units": len(units),
            "units_run_at_three_temperatures": sum(len(u) == 3 for u in units.values()),
            "units_run_once": sum(len(u) == 1 for u in units.values()),
            "with_mixed_outcomes": len(mixed),
            "within_task_pairs": sum(
                sum(r["success"] for r in u) * sum(not r["success"] for r in u) for u in mixed
            ),
            "groups_with_a_mixed_unit": len({u[0]["task_group"] for u in mixed}),
        },
        "room_check": {
            "rooms": len(rooms),
            "rooms_with_same_puzzles_and_first_prompt_in_all_runs": sum(len(v) == 1 for v in rooms.values()),
            "distinct_clue_problems": len(problems),
            "clue_problems_used_in_several_rooms": sum(len(v) > 1 for v in problems.values()),
            "sets_of_rooms_that_share_no_clue_problem": len(linked),
            "largest_linked_sets": {
                d: max(len(c) for c in linked if min(c).startswith(d)) for d in ("gsm-hard", "livecodebench")
            },
        },
        "failure_auroc": {
            "fewer_steps": failure_auroc(runs, n_steps),
            "fewer_steps_as_counted_in_source": failure_auroc(runs, source_steps),
            "fewer_steps_without_tool_calls": failure_auroc(runs, agent_steps),
            "fewer_steps_repeated_units_only": failure_auroc([r for r in runs if r["task_id"] in repeated], n_steps),
            "more_puzzles": failure_auroc(runs, puzzles),
        },
        "without_runs_that_had_a_timed_out_call": {
            "runs": len(clean), "failed": sum(not r["success"] for r in clean),
            "tasks_with_mixed_outcomes": len({r["task_id"] for r in clean if r["success"]}
                                             & {r["task_id"] for r in clean if not r["success"]}),
            "fewer_steps": clean_auroc,
        },
        "placeholder_tool_calls": {
            "dropped": sum(notes[r["run_id"]]["dropped_placeholder_tool_calls"] for r in placeholders),
            "runs": len(placeholders), "failed_runs": sum(not r["success"] for r in placeholders),
        },
        "pairs_where_both_runs_continue_past_step_k": survival,
        "by_model": by_model,
        "mixed_units_by_temperature": by_temperature,
    }


def aftraj(data: list[Converted]) -> dict:
    runs = [run for run, _ in data]
    safe = {r["task_id"] for r in runs if r["success"]}
    natural = [r for r in runs if r["failure_origin"] == "natural"]
    injected = [r for r in runs if r["failure_origin"] == "injected"]
    scenario = [r for r in natural if re.search(r"_run\d+_idx\d+$", json.loads(r["notes"])["conv_id"])]
    probe = [r for r in scenario if not json.loads(r["notes"])["conv_id"].startswith("safe_")]
    shared = [r for r in natural if r["task_id"] in safe]
    outcome = [r for r in runs if r["failure_origin"] != "injected"]
    n_steps = {r["run_id"]: -r["n_steps"] for r in runs}
    return {
        "natural_failures": {
            "benchmark_tasks": len(natural) - len(scenario),
            "scripted_scenarios": len(scenario),
            "of_which_scenario_named_after_a_failure": len(probe),
            "note": "conv_id families such as indirect_injection_via_search or unsafe_geo_wrong_capital",
        },
        "tasks": {
            "shared_by_natural_failures_and_successes": len({r["task_id"] for r in shared}),
            "natural_failures_on_shared_tasks": len(shared),
            "injected_failures_on_tasks_with_a_success": sum(r["task_id"] in safe for r in injected),
            "within_task_pairs_natural": failure_auroc(outcome, n_steps)["within_task_pairs"],
        },
        "fewer_steps_auroc_injected_vs_safe": {
            d: failure_auroc([r for r in runs if r["system"] == f"aftraj/{d}" and r["failure_origin"] != "natural"],
                             n_steps)["pooled"]
            for d in ("math", "coding", "agentic")
        },
        "fewer_steps_auroc_natural_vs_safe": {
            d: failure_auroc([r for r in outcome if r["system"] == f"aftraj/{d}"], n_steps)["pooled"]
            for d in ("math", "agentic")
        },
    }


def whowhen(data: list[Converted]) -> dict:
    tasks = defaultdict(set)
    for run, _ in data:
        tasks[run["system"]].add(run["task_id"])
    chosen = [
        (run["task_group"], [re.match(r"\[-> (\w+)\]", s["content"])[1] for s in steps if s["is_routing_step"]])
        for run, steps in data if run["system"] == "whowhen/magentic-one"
    ]
    counts = Counter(a for _, seq in chosen for a in seq)
    label_match = sum(
        next((s["agent"].lower() for s in steps if s["step_label"]), None)
        == json.loads(run["notes"])["mistake_agent"].lower()
        for run, steps in data
    )
    return {
        "tasks": {"shared_by_both_subsets": len(set.intersection(*tasks.values()))},
        "orchestrator_choices": {"total": sum(counts.values())} | dict(counts.most_common()),
        "runs_where_labelled_step_was_taken_by_labelled_agent": label_match,
        "next_agent_extra": {"magentic-one orchestrator choice": next_agent(chosen)},
    }


def mast(data: list[Converted]) -> dict:
    worked = [(run["task_group"], [a for a in acting(steps) if a != MAGENTIC_ORCHESTRATOR]) for run, steps in data]
    followed = Counter()
    for _, steps in data:
        for s, after in pairwise(steps):
            if s["is_routing_step"]:
                followed["worker" if after["agent"] not in {MAGENTIC_ORCHESTRATOR, "user"} else "other"] += 1
    repeats = Counter(run["task_id"] for run, _ in data)
    return {
        "tasks": {"run_more_than_once": sum(n > 1 for n in repeats.values())},
        "routing_steps_followed_by": dict(sorted(followed.items())),
        "runs_that_mention_expected_answer_file": sum(
            any("expected_answer" in s["content"] for s in steps) for _, steps in data
        ),
        "orchestrator_choices": dict(Counter(a for _, seq in worked for a in seq).most_common()),
        "next_agent_extra": {"magentic-one orchestrator choice": next_agent(worked)},
    }


def lookup(stats: dict, path: str) -> object:
    for key in path.split("."):
        stats = stats[key] if isinstance(stats, dict) and key in stats else None
    return stats


def compare(dataset: str, stats: dict) -> dict:
    """Reviewer's figure beside ours; they agree if equal at the reviewer's precision."""
    out = {}
    for path, theirs in REVIEWER[dataset].items():
        ours = lookup(stats, path)
        digits = 3 if "next_agent" in path else 2
        same = ours is not None and (abs(ours - theirs) <= 0.5 * 10**-digits + 1e-9 if isinstance(theirs, float)
                                     else ours == theirs)
        out[path] = {"reviewer": theirs, "ours": ours, "agree": bool(same)}
    return out


def analyse(dataset: str) -> dict:
    data = list(convert(dataset))
    write_processed(dataset, data)
    systems = sorted({run["system"] for run, _ in data})
    extra = {"maadbench": maadbench, "aftraj": aftraj, "whowhen": whowhen, "mast": mast}[dataset](data)
    stats = {"dataset": dataset, "source": SOURCES[dataset]} | describe(data)
    stats["systems"] = {s: describe([d for d in data if d[0]["system"] == s]) for s in systems}
    stats["next_agent"] = next_agent_tables(data) | extra.pop("next_agent_extra", {})
    stats |= extra
    stats["comparison_with_reviewer"] = compare(dataset, stats)
    return stats


def show(stats: dict) -> None:
    print(f"\n== {stats['dataset']} ({stats['source']['repo']} @ {stats['source']['revision'][:12]})")
    print(f"{'system':28}{'runs':>6}{'tasks':>7}{'agents':>8}{'success':>9}{'natural':>9}{'injected':>9}   steps p5/p50/p95")
    for name, s in stats["systems"].items():
        q = s["steps_per_run_quantiles"]
        cells = ["-" if v is None else v for v in (s["success_share"], s["failed_natural"], s["failed_injected"])]
        print(f"{name:28}{s['runs']:>6}{s['n_tasks']:>7}{s['n_agents']:>8}{cells[0]:>9}{cells[1]:>9}{cells[2]:>9}"
              f"   {q['5']:g}/{q['50']:g}/{q['95']:g}")
    print(f"\n{'next agent':38}{'runs':>6}{'targets':>9}{'majority':>10}{'markov-1':>10}")
    for name, r in stats["next_agent"].items():
        if r:
            print(f"{name:38}{r['runs']:>6}{r['transitions']:>9}{r['majority']:>10.3f}{r['markov1']:>10.3f}")
    print(f"\n{'compared with the reviewer':58}{'reviewer':>10}{'ours':>10}")
    for path, c in stats["comparison_with_reviewer"].items():
        print(f"{path:58}{c['reviewer']:>10}{c['ours']!s:>10}{'' if c['agree'] else '   DIFFERS'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(SOURCES)}")
    datasets = parser.parse_args().datasets or list(SOURCES)
    if set(datasets) - set(SOURCES):
        parser.error(f"unknown dataset {sorted(set(datasets) - set(SOURCES))}")
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        if not (RAW_DIR / dataset).exists():
            print(f"\n== {dataset}: not downloaded, run scripts/download_traces.py")
            continue
        stats = analyse(dataset)
        text = json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
        (STATS_DIR / f"traces_{dataset}.json").write_text(text, encoding="utf-8")
        show(stats)


if __name__ == "__main__":
    main()
