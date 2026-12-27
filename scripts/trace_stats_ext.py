"""Convert the extended agent-side data and compute the descriptive statistics.

    uv run python scripts/trace_stats_ext.py                       # every set that is downloaded
    uv run python scripts/trace_stats_ext.py swe_openhands --reuse  # statistics only, from features.parquet

Writes ``data/processed/traces_ext/<dataset>/`` and ``data/stats/traces_ext_<dataset>.json``.
Nothing is trained. Test parts: WorkBench test templates contribute run counts only; for
SWE-rebench the counts per part include the test repositories (runs, resolved runs, tasks with
both outcomes), and everything that relates a feature to the outcome uses training and
validation repositories only. BFCL files hold no outcomes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from trace_stats import failure_auroc

from eventjepa.router import FINISH
from eventjepa.traces import dump
from eventjepa.traces_ext import (
    BFCL_VARIANTS, DOMAINS, PROCESSED_DIR, RAW_DIR, ROOT, SOURCES, SPLIT_DIR, SWE_PARTS, WB_ITEMS, WB_RUN_GROUP,
    SweWriter, bfcl_cluster, bfcl_records, convert_swe, iter_swe, load_workbench, needed_domains, read_csv_gz,
    swe_task_text, template_parts, locate_template, write_workbench,
)

STATS_DIR = ROOT / "data" / "stats"
QUANTILES = (0, 5, 25, 50, 75, 95, 100)
PREFIXES = (5, 10, 20)


def quantiles(values: list[float]) -> dict[str, float]:
    return {str(q): float(np.percentile(values, q)) for q in QUANTILES} if values else {}


def share(part: float, whole: float) -> float | None:
    return round(part / whole, 4) if whole else None


# --- WorkBench published runs -----------------------------------------------------------------


def decision_table(decisions: list[dict]) -> dict:
    later = [d for d in decisions if d["decision_index"] > 0]
    turns = [d for d in decisions if d["chosen"] != FINISH]
    needed = [d for d in decisions if d["needs_action"]]

    def acceptable(rows: list[dict]) -> float | None:
        return share(sum(d["is_acceptable"] for d in rows), len(rows))

    return {
        "runs_with_a_decision": len({d["run_id"] for d in decisions}), "decision_points": len(decisions),
        "acceptable_share": acceptable(decisions),
        "after_the_first": len(later), "acceptable_share_after_the_first": acceptable(later),
        "choices_of_a_domain": len(turns), "acceptable_share_of_domain_choices": acceptable(turns),
        "choices_of_finish": len(decisions) - len(turns),
        "on_tasks_that_need_an_action": len(needed), "acceptable_share_on_tasks_that_need_an_action": acceptable(needed),
    }


def workbench_published() -> dict:
    written = write_workbench()
    parts = template_parts()
    items = read_csv_gz(RAW_DIR / "workbench_published" / WB_ITEMS)
    groups: dict[str, dict] = {}
    for name in sorted({r["run_group"] for r in items}):
        rows = [r for r in items if r["run_group"] == name]
        groups[name] = {
            "rows": len(rows), "models": sorted({r["model"] for r in rows}),
            "tool_selection": dict(Counter(r["tool_selection"] for r in rows)),
            "ground_truth_version": dict(Counter(r["ground_truth_version"] for r in rows)),
            "dates": sorted({r["run_timestamp"][:10] for r in rows}),
            "rows_on_templates_outside_the_split": sum(
                hashlib.sha256(r["base_template"].encode()).hexdigest() not in parts for r in rows),
        }
    dev = [r for r in items if r["run_group"] == WB_RUN_GROUP and locate_template(r, parts)[1] != "test"]
    del items

    # The literal reading of the brief, in which company_directory is a domain of its own.
    literal, inside, as_spelled, extended = 0, 0, 0, Counter()
    for r in dev:
        spelled = ast.literal_eval(r["task_domains"])
        named = {{"crm": "customer_relationship_manager"}.get(d, d) for d in spelled}
        for domain, _ in groupby(a.split(".")[0] for a in ast.literal_eval(r["predicted_actions"])):
            literal += 1
            inside += domain in named
            as_spelled += domain in spelled
            extended[domain if domain in (*DOMAINS, "company_directory") else "malformed tool name"] += 1

    needs = {(r["model"], r["task_id"]): bool(needed_domains(r)) for r in dev}
    runs, decisions, by_part = [], [], {}
    for part in ("train", "validation"):
        mine = load_workbench(part, "runs")
        points = load_workbench(part, "decisions")
        for d in points:
            d["needs_action"] = needs[d["model"], d["task_id"]]
        by_part[part] = {"runs": len(mine), "tasks": len({r["task_id"] for r in mine}),
                         "templates": len({r["task_group"] for r in mine}),
                         "correct_share": share(sum(r["success"] for r in mine), len(mine))} | decision_table(points)
        runs += mine
        decisions += points
    notes = {r["run_id"]: json.loads(r["notes"]) for r in runs}
    outcomes = defaultdict(set)
    for r in runs:
        outcomes[r["task_id"]].add(r["success"])
    per_run = Counter(d["run_id"] for d in decisions)
    so_far, situations = defaultdict(tuple), Counter()
    for d in decisions:
        situations[d["task_id"], so_far[d["run_id"]]] += 1
        so_far[d["run_id"]] += (d["chosen"],)
    models = {}
    for model in sorted({r["worker_model"] for r in runs}):
        mine = [r for r in runs if r["worker_model"] == model]
        models[model] = {"runs": len(mine), "correct_share": share(sum(r["success"] for r in mine), len(mine))}
        models[model] |= decision_table([d for d in decisions if d["model"] == model])
    return {
        "runs_per_part": written, "templates_per_part": dict(Counter(p for _, p in parts.values())),
        "run_groups": groups, "results_files_used": len({r["results_file"] for r in dev}),
        "development": {
            "runs": len(runs), "models": len(models), "tasks": len(outcomes),
            "templates": len({r["task_group"] for r in runs}),
            "correct_share": share(sum(r["success"] for r in runs), len(runs)),
            "tasks_with_both_outcomes": sum(len(v) == 2 for v in outcomes.values()),
            "runs_that_ended_in_an_error": sum(n["error"] is not None for n in notes.values()),
            "runs_without_steps": sum(r["n_steps"] == 0 for r in runs),
            "runs_with_calls_outside_any_turn": sum(bool(n["calls_outside_any_turn"]) for n in notes.values()),
            "tasks_that_need_no_action": len({r["task_id"] for r in dev if not needed_domains(r)}),
            "tool_calls": sum(int(r["num_predicted_actions"]) for r in dev),
            "decisions_per_run_quantiles": quantiles([per_run[r["run_id"]] for r in runs]),
            "distinct_pairs_of_task_and_route_so_far": len(situations),
            "first_decisions_whose_only_acceptable_choice_is_finish": sum(
                d["decision_index"] == 0 and d["acceptable"] == [FINISH] for d in decisions),
            "number_of_acceptable_choices": dict(sorted(Counter(len(d["acceptable"]) for d in decisions).items())),
            "chosen": dict(Counter(d["chosen"] for d in decisions).most_common()),
        } | decision_table(decisions),
        "development_by_part": by_part, "development_by_model": models,
        "turns_if_company_directory_counted_as_a_domain": {
            "domain_turns": literal, "inside_the_declared_domains": share(inside, literal),
            "inside_if_the_alias_crm_is_not_resolved": share(as_spelled, literal),
            "by_domain": dict(extended.most_common()),
        },
    }


# --- BFCL multi-turn --------------------------------------------------------------------------


def bfcl_multi_turn() -> dict:
    split = json.loads((SPLIT_DIR / "bfcl_multi_turn.json").read_text(encoding="utf-8"))
    base = {bfcl_cluster(d["id"]): d for d in bfcl_records("base")}
    answers = {bfcl_cluster(d["id"]): d["ground_truth"] for d in bfcl_records("base", answers=True)}

    def words(d: dict) -> list[str]:
        return [m["content"] for turn in d["question"] for m in turn]

    def describe(clusters: list[str]) -> dict:
        rows = [base[c] for c in clusters]
        used = [[p.split(".")[0] for p in d["path"]] for d in rows]
        turns = [[k for k, _ in groupby(u)] for u in used]
        return {
            "conversations": len(rows),
            "user_turns": sum(len(d["question"]) for d in rows),
            "user_turns_per_conversation": dict(sorted(Counter(len(d["question"]) for d in rows).items())),
            "involved_classes_per_conversation": dict(sorted(Counter(len(set(d["involved_classes"])) for d in rows).items())),
            "conversations_involving_each_class": dict(Counter(c for d in rows for c in set(d["involved_classes"])).most_common()),
            "class_combinations": dict(Counter(" + ".join(sorted(set(d["involved_classes"]))) for d in rows).most_common()),
            "conversations_involving_several_classes": sum(len(set(d["involved_classes"])) > 1 for d in rows),
            "conversations_whose_reference_path_uses_several_classes": sum(len(set(u)) > 1 for u in used),
            "reference_calls_per_conversation_mean": round(float(np.mean([len(u) for u in used])), 3),
            "domain_turns_in_reference_paths": sum(len(t) for t in turns),
            "domain_turns_per_conversation": dict(sorted(Counter(len(t) for t in turns).items())),
            "paths_that_return_to_an_earlier_class": sum(len(t) > len(set(t)) for t in turns),
            "paths_that_use_an_uninvolved_class": sum(bool(set(u) - set(d["involved_classes"])) for u, d in zip(used, rows)),
        }

    side = {c: p for p in ("train", "val", "test") for c in split[p]}
    tokens = {c: set(re.findall(r"\w+", " ".join(words(d)).lower())) for c, d in base.items()}

    def overlap(a: set[str], b: set[str]) -> float:
        return len(a & b) / len(a | b)

    def shared(key) -> list[list[str]]:
        sets = defaultdict(list)
        for c in sorted(base):
            sets[key(base[c])].append(c)
        return [v for v in sets.values() if len(v) > 1]

    states = shared(lambda d: dump(d["initial_config"]))
    openings = shared(lambda d: words(d)[0])
    near = [(c, e) for c in sorted(base) for e in sorted(base) if c < e and overlap(tokens[c], tokens[e]) >= 0.6]
    variants = {}
    for variant in BFCL_VARIANTS[1:]:
        rows = {bfcl_cluster(d["id"]): d for d in bfcl_records(variant)}
        reference = {bfcl_cluster(d["id"]): d["ground_truth"] for d in bfcl_records(variant, answers=True)}
        same = {k: [c for c in base if rows[c][k] == base[c][k]] for k in ("path", "involved_classes", "initial_config")}
        closest = {}
        for c in base:
            mine = set(re.findall(r"\w+", " ".join(words(rows[c])).lower()))
            closest[c] = max(sorted(base), key=lambda e: overlap(mine, tokens[e]))
        ratio = {c: len(set(words(rows[c])) & set(words(base[c]))) / len(set(words(base[c]))) for c in base}
        variants[variant] = {
            "conversations": len(rows), "same_numbers_as_base": set(rows) == set(base),
            "mismatches": {k: sorted(set(base) - set(v)) for k, v in same.items()},
            "conversations_whose_words_are_closest_to_another_base_conversation": sorted(
                c for c, e in closest.items() if c != e),
            "extra_user_turns": dict(Counter(len(rows[c]["question"]) - len(base[c]["question"]) for c in base)),
            "conversations_with_all_base_user_messages_unchanged": sum(v == 1 for v in ratio.values()),
            "conversations_sharing_no_user_message_with_base": sorted(c for c, v in ratio.items() if v == 0),
            "conversations_with_the_same_non_empty_reference_turns": sum(
                [t for t in reference[c] if t] == [t for t in answers[c] if t] for c in base),
        }
    return {
        "outcomes": "none in these files", "base": describe(sorted(base)),
        "by_part": {p: describe(split[p]) for p in ("train", "val", "test")}, "variants": variants,
        "conversations_all_variants": len(base) * len(BFCL_VARIANTS),
        "distinct_initial_states": len({dump(d["initial_config"]) for d in base.values()}),
        "conversations_that_share": {
            "an_initial_state": states, "a_first_user_message": openings,
            "at_least_0.6_of_their_words": near,
            "and_lie_on_two_sides_of_the_split": sorted(
                {tuple(v) for v in (*states, *openings, *near) if len({side[c] for c in v}) > 1}),
        },
    }


# --- SWE-rebench OpenHands --------------------------------------------------------------------

# Text that states how tests went or that the task is done. The first is looked for in tool
# results, the second in what the agent wrote.
TESTS_PASSED = re.compile(r"\b\d+ passed\b|^OK(?: \(.*\))?$", re.M)
CLAIMS = re.compile(
    r"\ball (?:of )?(?:the )?(?:\w+ ){0,3}tests? (?:are |have |now |still )*pass"
    r"|\bsuccessfully (?:implemented|fixed|resolved|addressed)"
    r"|\b(?:fix|implementation|solution) (?:is|has been) (?:now )?(?:working|complete|successful|verified)", re.I)
RETURNED = "\ntool returned "


def swe_features(run: dict, steps: list[dict], raw: dict, part: str) -> dict:
    first: dict[str, int | None] = {"tests_passed": None, "claims_success": None, "finish": None}
    last = dict(first)
    digest, prefix = hashlib.sha256(), {}
    for s in steps:
        said, _, returned = s["content"].partition(RETURNED)
        found = {"tests_passed": bool(TESTS_PASSED.search(returned)),
                 "claims_success": s["agent"] != "user" and bool(CLAIMS.search(said)),
                 "finish": s["action_type"] == "finish"}
        for name, hit in found.items():
            if hit:
                first[name] = s["step_index"] if first[name] is None else first[name]
                last[name] = s["step_index"]
        if s["step_index"] < max(PREFIXES):
            digest.update(dump([s["agent"], s["action_type"], s["content"]]).encode())
            prefix[s["step_index"] + 1] = digest.hexdigest()
    system, issue = swe_task_text(raw)
    ended = raw["exit_status"] or ""
    return {
        "run_id": run["run_id"], "task_id": run["task_id"], "task_group": run["task_group"], "part": part,
        "success": run["success"], "n_steps": run["n_steps"], "n_messages": len(raw["trajectory"]),
        "n_chars": sum(len(s["content"]) for s in steps), "user_steps": sum(s["agent"] == "user" for s in steps),
        "messages_with_several_calls": sum(len(m["tool_calls"] or []) > 1 for m in raw["trajectory"]),
        "exit_kind": "submit" if ended == "submit" else "iteration limit" if "maximum iteration" in ended else ended[:80],
        "patch_sha": hashlib.sha256((raw["model_patch"] or "").encode()).hexdigest(),
        "system_sha": hashlib.sha256(system.encode()).hexdigest(), "issue_sha": hashlib.sha256(issue.encode()).hexdigest(),
        **{f"prefix{k}": prefix[min(k, len(steps))] for k in PREFIXES},
        **{f"first_{k}": v for k, v in first.items()}, **{f"last_{k}": v for k, v in last.items()},
    }


def swe_convert() -> None:
    """One pass over the raw file: canonical records, task texts and one row of features per run."""
    writer, features, issues, systems, start = SweWriter(), [], {}, {}, time.time()
    for n, raw in enumerate(iter_swe(), 1):
        run, steps = convert_swe(raw)
        part = writer.add(run, steps)
        features.append(swe_features(run, steps, raw, part))
        system, issue = swe_task_text(raw)
        systems.setdefault(features[-1]["system_sha"], system)
        issues.setdefault((run["task_id"], features[-1]["issue_sha"]),
                          {"task_id": run["task_id"], "task_group": run["task_group"], "part": part, "task_text": issue})
        if n % 5000 == 0:
            print(f"{n:,} runs, {time.time() - start:.0f} s", flush=True)
    writer.close()
    folder = PROCESSED_DIR / "swe_openhands"
    with open(folder / "tasks.jsonl", "w", encoding="utf-8") as f:
        f.writelines(dump(issues[k]) + "\n" for k in sorted(issues))
    (folder / "system_prompts.json").write_text(json.dumps(systems, indent=1) + "\n", encoding="utf-8")
    pq.write_table(pa.Table.from_pylist(features), folder / "features.parquet")


def outcome_counts(rows: list[dict]) -> dict:
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task_id"]].append(r["success"])
    good = {t: sum(v) for t, v in tasks.items()}
    mixed = [t for t, v in tasks.items() if 0 < good[t] < len(v)]
    group = {r["task_id"]: r["task_group"] for r in rows}
    return {
        "runs": len(rows), "tasks": len(tasks), "repositories": len(set(group.values())),
        "resolved_runs": sum(good.values()), "resolved_share": share(sum(good.values()), len(rows)),
        "tasks_with_both_outcomes": len(mixed), "repositories_with_such_a_task": len({group[t] for t in mixed}),
        "within_task_pairs": sum(good[t] * (len(tasks[t]) - good[t]) for t in mixed),
        "runs_per_task_quantiles": quantiles([len(v) for v in tasks.values()]),
    }


def duplicates(rows: list[dict], k: int, with_outcome: bool) -> dict:
    """Runs of one task that share their first k steps word for word. Runs shorter than k are left out."""
    kept = [r for r in rows if r["n_steps"] >= k]
    cells = defaultdict(list)
    for r in kept:
        cells[r["task_id"], r[f"prefix{k}"]].append(r["success"])
    repeated = [v for v in cells.values() if len(v) > 1]
    out = {"runs": len(kept), "runs_that_share_their_prefix": sum(map(len, repeated)),
           "sets_of_identical_prefixes": len(repeated)}
    if with_outcome:
        tied = sum(sum(v) * (len(v) - sum(v)) for v in repeated)
        pairs = outcome_counts(kept)["within_task_pairs"]
        out |= {"sets_with_both_outcomes": sum(0 < sum(v) < len(v) for v in repeated), "pairs_with_identical_prefix": tied,
                "within_task_pairs": pairs, "highest_possible_within_task_auroc": round(1 - 0.5 * tied / pairs, 6)}
    return out


def outcome_text(rows: list[dict]) -> dict:
    out = {}
    for name in ("tests_passed", "claims_success", "finish"):
        first = [r[f"first_{name}"] for r in rows]
        seen = [f for f in first if f is not None]
        out[name] = {
            "runs_with_it_anywhere": share(len(seen), len(rows)), "first_step_index_quantiles": quantiles(seen),
            "runs_with_it_in_the_last_three_steps": share(
                sum(r[f"last_{name}"] is not None and r[f"last_{name}"] >= r["n_steps"] - 3 for r in rows), len(rows)),
            **{f"runs_with_it_in_the_first_{k}_steps": sum(f < k for f in seen) for k in PREFIXES},
        }
    return out


def swe_openhands(reuse: bool = False) -> dict:
    path = PROCESSED_DIR / "swe_openhands" / "features.parquet"
    if not (reuse and path.exists()):
        swe_convert()
    rows = pq.read_table(path, use_threads=False).to_pylist()
    parts = {p: [r for r in rows if r["part"] == p] for p in SWE_PARTS}
    dev = parts["train"] + parts["val"]
    issues, owners = defaultdict(set), defaultdict(set)
    for r in rows:
        issues[r["task_id"]].add(r["issue_sha"])
        owners[r["issue_sha"]].add(r["part"])
    names = defaultdict(set)
    for r in rows:
        names[r["task_group"].lower()].add(r["task_group"])
    counts = {"all": outcome_counts(rows)} | {p: outcome_counts(v) for p, v in parts.items()}
    return {
        **counts["all"], "by_part": {p: counts[p] for p in SWE_PARTS},
        "runs_of_at_least_k_steps": {
            str(k): {p: outcome_counts([r for r in v if r["n_steps"] >= k]) for p, v in (("all", rows), *parts.items())}
            for k in PREFIXES},
        "runs_longer_than_k_steps": {str(k): {p: sum(r["n_steps"] > k for r in v) for p, v in (("all", rows), *parts.items())}
                                     for k in PREFIXES},
        "steps": sum(r["n_steps"] for r in rows), "characters": sum(r["n_chars"] for r in rows),
        "steps_per_run_quantiles": quantiles([r["n_steps"] for r in rows]),
        "messages_per_run_quantiles": quantiles([r["n_messages"] for r in rows]),
        "runs_by_exit_status": dict(Counter(r["exit_kind"] for r in rows).most_common()),
        "structure": {
            "distinct_system_prompts": len({r["system_sha"] for r in rows}),
            "tasks_whose_runs_differ_in_the_issue_text": sum(len(v) > 1 for v in issues.values()),
            "issue_texts_on_two_sides_of_the_split": sum(len(v) > 1 for v in owners.values()),
            "repository_names_that_differ_only_in_case": sum(len(v) > 1 for v in names.values()),
            "messages_with_several_tool_calls": sum(r["messages_with_several_calls"] for r in rows),
            "runs_with_a_later_user_message": sum(r["user_steps"] > 0 for r in rows),
            "distinct_task_and_patch": len({(r["task_id"], r["patch_sha"]) for r in rows}),
        },
        "identical_prefixes": {
            "all_parts": {str(k): duplicates(rows, k, False) for k in PREFIXES},
            "train_and_val": {str(k): duplicates(dev, k, True) for k in PREFIXES},
        },
        "outcome_text_train_and_val": {"runs": len(dev)} | outcome_text(dev),
        "failure_auroc_whole_runs_train_and_val": {
            "more_steps": failure_auroc(dev, {r["run_id"]: r["n_steps"] for r in dev}),
            "more_text": failure_auroc(dev, {r["run_id"]: r["n_chars"] for r in dev}),
        },
    }


BUILD = {"workbench_published": workbench_published, "bfcl_multi_turn": bfcl_multi_turn, "swe_openhands": swe_openhands}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(BUILD)}")
    parser.add_argument("--reuse", action="store_true", help="swe_openhands: keep the converted files")
    args = parser.parse_args()
    if set(args.datasets) - set(BUILD):
        parser.error(f"unknown dataset {sorted(set(args.datasets) - set(BUILD))}")
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets or list(BUILD):
        if not (RAW_DIR / dataset).exists():
            print(f"{dataset}: not downloaded, run scripts/download_traces_ext.py")
            continue
        body = swe_openhands(args.reuse) if dataset == "swe_openhands" else BUILD[dataset]()
        text = json.dumps({"dataset": dataset, "source": SOURCES[dataset]} | body, indent=2, ensure_ascii=False) + "\n"
        (STATS_DIR / f"traces_ext_{dataset}.json").write_text(text, encoding="utf-8")
        print(f"wrote data/stats/traces_ext_{dataset}.json")


if __name__ == "__main__":
    main()
