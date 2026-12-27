"""Extended agent-side data. The hand-made records run everywhere; tests that need the
downloaded or converted files skip when those are absent."""

import copy
import importlib.util
import itertools
import json
import sys
from collections import Counter

import pytest

from eventjepa import traces_ext as ext
from eventjepa.router import FINISH
from eventjepa.traces import dump

SENTINEL = "LEAKED-LABEL"
ROOT = ext.ROOT


def load_script(name):
    sys.path.insert(0, str(ROOT / "scripts"))  # trace_stats_ext imports trace_stats
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def model_view(steps):
    return [{f: s[f] for f in ext.MODEL_INPUT_FIELDS} for s in steps]


def need(path):
    if not path.exists():
        pytest.skip(f"{path.name} is absent")
    return path


# --- hand-made records ---


def wb_record(actions, results, domains, truth=("email.send_email.func(recipient='a')",), error="", correct="True"):
    """A published run as its two source rows. ``actions`` are (tool, arguments)."""
    called = [f"{name}.func({', '.join(f'{k}={v!r}' for k, v in args.items())})" for name, args in actions]
    trace = [f"TraceStep(llm_input='[]', llm_output='{{}}', action={n!r}, action_input={a!r}, observation={r!r})"
             for (n, a), r in zip(actions, results, strict=True)]
    trace.append("TraceStep(llm_input='[]', llm_output='', action='Final Answer', action_input='Done', observation='')")
    row = {"model": "m", "task_id": "email-001", "task": "Tell A", "predicted_actions": repr(called), "error": error,
           "correct": correct, "results_file": "f", "task_domains": repr(list(domains)),
           "ground_truth_actions": repr(list(truth)), "unwanted_side_effects": "False"}
    response = f"AgentResult(output='Done', intermediate_steps=[], trace=[{', '.join(trace)}])"
    return row, {"task": "Tell A", "function_calls": repr(called), "full_response": response, "error": error}


WB_ACTIONS = [
    ("company_directory.find_email_address", {"name": "a"}), ("calendar.search_events", {"query": "a"}),
    ("company_directory.find_email_address", {"name": "b"}), ("calendar.search_events", {"query": "b"}),
    ("company_directory.find_email_address", {"name": "c"}), ("email.send_email", {"recipient": "a"}),
    ("calendar.delete_event", {"event_id": "1"}), ("company_directory.find_email_address", {"name": "d"}),
]
WB_RESULTS = ['["a@x"]', "[]", '["b@x"]', "[]", '["c@x"]', "Email sent successfully.", "Event not found.", "[]"]


def message(role, content="", calls=(), reply_to=None):
    return {"role": role, "content": content, "name": None, "tool_call_id": reply_to,
            "tool_calls": [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in calls] or None}


SWE = {
    "trajectory_id": "t1", "instance_id": "org__repo-1", "repo": "org/repo", "resolved": 1, "exit_status": "submit",
    "model_patch": "diff", "gen_tests_correct": 1.0, "pred_passes_gen_tests": None,
    "trajectory": [
        message("system", "You are an agent."), message("user", "Fix the issue."),
        message("assistant", "I look.", [("c1", "execute_bash", '{"command": "ls"}')]),
        message("tool", "a.py", reply_to="c1"),
        message("assistant", "Two at once.", [("c2", "think", '{"thought": "x"}'), ("c3", "execute_bash", '{"command": "pytest"}')]),
        message("tool", "logged", reply_to="c2"), message("tool", "3 passed in 1s", reply_to="c3"),
        message("assistant", "Shall I go on?"), message("user", "Continue."),
        message("assistant", "All tests pass.", [("c4", "finish", '{"message": "done"}')]),
    ],
}


def test_swe_steps():
    run, steps = ext.convert_swe(SWE)
    ext.validate(run, steps)
    assert [(s["agent"], s["action_type"], s["tool_name"]) for s in steps] == [
        ("openhands", "tool_call", "execute_bash"), ("openhands", "tool_call", "think"),
        ("openhands", "tool_call", "execute_bash"), ("openhands", "message", None), ("user", "message", None),
        ("openhands", "finish", "finish"),
    ]
    assert steps[0]["content"] == 'I look.\ncall execute_bash {"command": "ls"}\ntool returned a.py'
    assert steps[2]["content"] == 'call execute_bash {"command": "pytest"}\ntool returned 3 passed in 1s'
    assert (run["task_id"], run["task_group"]) == ("swe_openhands/org__repo-1", "swe_openhands/org/repo")
    assert ext.swe_task_text(SWE) == ("You are an agent.", "Fix the issue.")


def assert_swe_does_not_leak(raw):
    flipped = copy.deepcopy(raw) | {"resolved": 1 - raw["resolved"]}
    flipped |= dict.fromkeys(("exit_status", "model_patch", "gen_tests_correct", "pred_passes_gen_tests"), SENTINEL)
    (run, steps), (run2, steps2) = ext.convert_swe(raw), ext.convert_swe(flipped)
    assert steps == steps2 and SENTINEL not in dump(model_view(steps2))
    assert run["success"] != run2["success"]
    labels = ("success", "failure_origin", "notes")
    assert {k: v for k, v in run.items() if k not in labels} == {k: v for k, v in run2.items() if k not in labels}


def test_outcome_columns_reach_no_model_input():
    assert set(ext.SWE_LABEL_COLUMNS) == {"resolved", "exit_status", "model_patch", "gen_tests_correct", "pred_passes_gen_tests"}
    assert not {"success", "failure_origin", "notes", "step_label"} & set(ext.MODEL_INPUT_FIELDS)
    assert_swe_does_not_leak(SWE)


def test_workbench_turns():
    row, detail = wb_record(WB_ACTIONS, WB_RESULTS, ["email", "calendar"])
    run, steps, decisions = ext.convert_workbench(row, detail, "email/00")
    ext.validate(run, steps)
    # Directory look-ups join the turn they lead to, and the last one joins the last turn.
    assert [d["chosen"] for d in decisions] == ["calendar", "email", "calendar", FINISH]
    assert [d["acceptable"] for d in decisions] == [["calendar", "email"], ["email"], [FINISH], [FINISH]]
    assert [d["is_acceptable"] for d in decisions] == [True, True, False, True]
    assert [s["agent"] for s in steps if not s["is_routing_step"]] == ["calendar"] * 4 + ["email"] * 2 + ["calendar"] * 2
    assert steps[-3]["tool_name"] == "calendar.delete_event" and steps[-3]["status"] == "error"
    state = ext.decision_state(decisions[1], steps)
    assert state["text"] == "Tell A" and [t["agent"] for t in state["turns"]] == ["calendar"]
    # The look-up for "c" served the email turn, so it is not shown before that choice.
    assert [c["arguments"].get("name") for c in state["turns"][0]["calls"]] == ["a", None, "b", None]
    assert ext.decision_state(decisions[0], steps)["turns"] == []


def test_workbench_error_run_has_no_finish_decision():
    row, detail = wb_record(WB_ACTIONS[:2], WB_RESULTS[:2], ["email"], error="Agent stopped", correct="False")
    run, steps, decisions = ext.convert_workbench(row, detail, "email/00")
    ext.validate(run, steps)
    assert [d["chosen"] for d in decisions] == ["calendar"] and steps[-1]["action_type"] == "tool_call"
    row, detail = wb_record([], [], ["email"], error="Agent stopped", correct="False")
    detail["full_response"] = ""
    assert ext.convert_workbench(row, detail, "email/00")[1:] == ([], [])


def test_workbench_labels_and_outcome_stay_out_of_the_state():
    row, detail = wb_record(WB_ACTIONS, WB_RESULTS, ["email", "calendar"])
    changed = row | {"correct": "False", "task_domains": "['analytics']", "ground_truth_actions": f"['{SENTINEL}']",
                     "unwanted_side_effects": "True"}
    run, steps, decisions = ext.convert_workbench(row, detail, "email/00")
    run2, steps2, decisions2 = ext.convert_workbench(changed, detail, "email/00")
    assert steps == steps2 and run["success"] != run2["success"]
    assert [ext.decision_state(d, steps) for d in decisions] == [ext.decision_state(d, steps2) for d in decisions2]
    assert decisions[0]["acceptable"] != decisions2[0]["acceptable"] == ["analytics"]


def test_parsing_never_evaluates():
    for text in ("__import__('os').system('true')", "a.b.func(x=open('y'))", "a.b"):
        with pytest.raises(ValueError):
            ext.parse_call(text)
    assert ext.parse_call("email.send_email.func(body='a.func(b)')") == ("email.send_email", {"body": "a.func(b)"})


def test_constants_equal_the_testbed():
    workbench, system = pytest.importorskip("testbed.workbench"), pytest.importorskip("testbed.system")
    assert ext.DOMAINS == workbench.DOMAINS and ext.CANDIDATES == system.CANDIDATES
    assert ext.DOMAIN_ALIASES == workbench._ALIASES and ext.ERROR_MARKS == workbench._ERROR_MARKS
    assert ext.SOURCES["workbench_published"]["revision"] == workbench.COMMIT


def test_labels_agree_with_the_testbed():
    analysis, system = pytest.importorskip("testbed.analysis"), pytest.importorskip("testbed.system")
    workbench = pytest.importorskip("testbed.workbench")
    choices = ("calendar", "email", "analytics", FINISH)
    for needed in ((), ("email",), ("calendar", "email")):
        for n in range(1, 5):
            for route in itertools.product(choices, repeat=n):
                got = [c in ok for c, ok in zip(route, ext.acceptable_choices(route, needed))]
                assert (sum(got), n) == analysis._step_accuracy(list(route), list(needed))
    for truth in ((), ("email.send_email.func()",)):
        row, _ = wb_record([], [], ["email", "crm", "calendar"], truth=truth)
        task = workbench.Task("t", "g", "x", truth, ("calendar", "customer_relationship_manager", "email"))
        assert ext.needed_domains(row) == system.oracle_order(task)


def test_validate_rejects_bad_records():
    run, steps = ext.convert_swe(SWE)
    for bad in ([steps[0] | {"selected": "email"}, *steps[1:]], [steps[0] | {"extra": 1}, *steps[1:]],
                [steps[0] | {"content": None}, *steps[1:]], steps[:-1]):
        with pytest.raises(ValueError):
            ext.validate(run, bad)


@pytest.fixture
def small_store(tmp_path, monkeypatch):
    """Converted WorkBench files with one hand-made decision per part, and a log of their own."""
    monkeypatch.setattr(ext, "ACCESS_LOG", tmp_path / "ACCESS.md")
    folder = tmp_path / "workbench_published"
    folder.mkdir()
    groups = {}
    for group, part in ext.template_parts().values():
        groups.setdefault(part, group)
    for side, parts in (("dev", ("train", "validation")), ("test", ("test",))):
        (folder / f"{side}_decisions.jsonl").write_text("".join(dump({"task_group": groups[p]}) + "\n" for p in parts))
    return tmp_path, groups


def test_guard(small_store):
    folder, groups = small_store
    for part in ("train", "validation"):
        assert ext.load_workbench(part, out_dir=folder) == [{"task_group": groups[part]}]
    with pytest.raises(PermissionError):
        ext.load_workbench("test", out_dir=folder)
    with pytest.raises(ValueError):
        ext.load_workbench("test", confirmatory=True, out_dir=folder)
    for call in (ext.load_swe_runs, ext.iter_swe_steps):
        with pytest.raises(PermissionError):
            call("test", out_dir=folder)
    assert not ext.ACCESS_LOG.exists()
    assert ext.load_workbench("test", confirmatory=True, purpose="unit | test", out_dir=folder) == [
        {"task_group": groups["test"]}]
    lines = ext.ACCESS_LOG.read_text().splitlines()
    assert len(lines) == 1 and "unit / test" in lines[0] and lines[0].count("|") == 6


def test_split_procedure():
    splits = load_script("make_trace_splits_ext")
    stratum = {f"c{i:03d}": "one" if i % 3 else "several" for i in range(100)}
    parts = splits.assign(stratum, splits.BFCL_FRACTIONS)
    assert parts == splits.assign(dict(reversed(stratum.items())), splits.BFCL_FRACTIONS)
    assert sorted(itertools.chain(*parts.values())) == sorted(stratum)
    links = [["c000", "c001"], ["c002", "c003", "c004"]]
    linked = splits.assign(stratum, splits.BFCL_FRACTIONS, links)
    assert all(any(set(v) <= set(p) for p in linked.values()) for v in links)
    assert {p: Counter(stratum[c] for c in v) for p, v in linked.items()} == {
        p: Counter(stratum[c] for c in v) for p, v in parts.items()}
    assert splits.sizes(65, splits.BFCL_FRACTIONS) == {"test": 33, "train": 26, "val": 6}


def test_duplicate_prefix_bound():
    stats = load_script("trace_stats_ext")
    rows = [{"task_id": t, "task_group": "g", "prefix5": p, "n_steps": n, "success": ok}
            for t, p, n, ok in (("a", "x", 9, True), ("a", "x", 9, False), ("a", "y", 9, True), ("b", "x", 9, False),
                                ("a", "x", 3, False))]
    got = stats.duplicates(rows, 5, True)
    assert (got["runs"], got["runs_that_share_their_prefix"], got["pairs_with_identical_prefix"]) == (4, 2, 1)
    assert got["within_task_pairs"] == 2 and got["highest_possible_within_task_auroc"] == 0.75


def test_outcome_text_positions():
    stats = load_script("trace_stats_ext")
    run, steps = ext.convert_swe(SWE)
    got = stats.swe_features(run, steps, SWE, "train")
    assert (got["first_tests_passed"], got["first_claims_success"], got["first_finish"]) == (2, 5, 5)


def test_downloader_refuses_paths_outside_its_folder():
    download = load_script("download_traces_ext")
    for name in ("../x", "/etc/x", "a/../../x", ""):
        with pytest.raises(ValueError):
            download.safe_target("swe_openhands", name)


# --- on the downloaded files ---


@pytest.mark.parametrize("dataset", ext.SOURCES)
def test_checksums(dataset):
    folder = need(ext.RAW_DIR / dataset)
    prefix = f"{ext.CHECKSUM_PREFIX}/{dataset}/"
    recorded = {k.removeprefix(prefix): v for k, v in ext.read_checksums().items() if k.startswith(prefix)}
    present = {p.relative_to(folder).as_posix(): ext.sha256_file(p) for p in folder.rglob("*") if p.is_file()}
    assert recorded and present == recorded
    assert ext.SOURCES[dataset]["revision"] in (ROOT / "data" / "TRACES_EXTENDED.md").read_text(encoding="utf-8")


def test_scout_checksums():
    known = ext.read_checksums()
    assert known["traces_ext/swe_openhands/trajectories.parquet"] == (
        "14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1")
    assert known[f"traces_ext/workbench_published/{ext.WB_ITEMS}"] == (
        "6035fb112bbb4fb48cd56d643898cac43c42c2d11bc6d2bb0e595d8d31ea2216")


@pytest.mark.parametrize("name", ["swe_openhands", "bfcl_multi_turn"])
def test_splits_are_disjoint_and_reproducible(name):
    need(ext.RAW_DIR / name)
    splits = load_script("make_trace_splits_ext")
    stored = json.loads((ext.SPLIT_DIR / f"{name}.json").read_text())
    assert stored == json.loads(json.dumps({"swe_openhands": splits.swe_split, "bfcl_multi_turn": splits.bfcl_split}[name]()))
    clusters = [c for p in ("train", "val", "test") for c in stored[p]]
    assert len(clusters) == len(set(clusters)) == {"swe_openhands": 1823, "bfcl_multi_turn": 200}[name]


def test_first_swe_runs():
    need(ext.RAW_DIR / "swe_openhands")
    parts, seen = ext.swe_parts(), 0
    for raw in ext.iter_swe():
        if parts[f"swe_openhands/{raw['repo']}"] != "test":
            ext.validate(*ext.convert_swe(raw))
            assert_swe_does_not_leak(raw)
            seen += 1
        if seen == 40:
            break
    assert seen == 40


def test_converted_swe_files():
    pq = pytest.importorskip("pyarrow.parquet")
    parts, total, tasks = ext.swe_parts(), 0, Counter()
    for part in ext.SWE_PARTS:
        # Identifiers and step counts only; no outcome is read.
        runs = pq.read_table(need(ext.swe_file(part, "runs")), columns=["run_id", "task_id", "task_group", "n_steps"],
                             use_threads=False)
        assert all(parts[g] == part for g in runs["task_group"].to_pylist())
        assert pq.ParquetFile(ext.swe_file(part, "steps")).metadata.num_rows == sum(runs["n_steps"].to_pylist())
        assert len(set(runs["run_id"].to_pylist())) == runs.num_rows
        total += runs.num_rows
        tasks.update(set(runs["task_id"].to_pylist()))
    assert total == 67074 and len(tasks) == 6306 and set(tasks.values()) == {1}
    steps = list(itertools.islice(ext.iter_swe_steps("val", first=5), 50))
    assert [s["step_index"] for s in steps] == [0, 1, 2, 3, 4] * 10
    assert all(list(s) == list(ext.STEP_FIELDS) for s in steps)


def test_workbench_files_are_separated():
    folder = need(ext.PROCESSED_DIR / "workbench_published" / "dev_runs.jsonl").parent
    part_of = dict(ext.template_parts().values())
    rows = Counter()
    for side in ("dev", "test"):
        for kind in ext.WB_FILES:
            with open(folder / f"{side}_{kind}.jsonl", encoding="utf-8") as f:
                for line in f:  # of the test files, only the template identifier is used
                    part = part_of[json.loads(line)["task_group"]]
                    assert (part == "test") == (side == "test")
                    rows[part] += kind == "runs"
    assert rows == {"train": 6480, "validation": 1680, "test": 8400}


def test_workbench_development_runs():
    need(ext.PROCESSED_DIR / "workbench_published" / "dev_runs.jsonl")
    analysis, system = pytest.importorskip("testbed.analysis"), pytest.importorskip("testbed.system")
    from testbed.workbench import available, load_tasks

    if not available():
        pytest.skip("WorkBench is not downloaded")
    tasks = {t.task_id: t for t in load_tasks()}
    for part in ("train", "validation"):
        steps, decisions = {}, {}
        for s in ext.load_workbench(part, "steps"):
            steps.setdefault(s["run_id"], []).append({f: s[f] for f in ext.STEP_FIELDS})
        for d in ext.load_workbench(part, "decisions"):
            decisions.setdefault(d["run_id"], []).append(d)
        for run in ext.load_workbench(part, "runs"):
            task, mine = tasks[run["task_id"]], decisions.get(run["run_id"], [])
            assert run["task_group"] == task.task_group and all(d["task_text"] == task.text for d in mine)
            if run["n_steps"]:
                ext.validate({f: run[f] for f in ext.RUN_FIELDS}, steps[run["run_id"]])
            route = [d["chosen"] for d in mine]
            assert (sum(d["is_acceptable"] for d in mine), len(mine)) == analysis._step_accuracy(
                route, list(system.oracle_order(task)))


def test_every_named_results_file_is_present():
    base = need(ext.RAW_DIR / "workbench_published")
    rows = ext.read_csv_gz(base / ext.WB_ITEMS)
    named = {r["results_file"] for r in rows if r["run_group"] == ext.WB_RUN_GROUP}
    assert len(named) == 144 and all((base / n).exists() for n in named)


@pytest.mark.parametrize("variant", ext.BFCL_VARIANTS)
def test_bfcl_variants_match_their_base(variant):
    need(ext.RAW_DIR / "bfcl_multi_turn")
    base = {ext.bfcl_cluster(d["id"]): d for d in ext.bfcl_records("base")}
    rows = {ext.bfcl_cluster(d["id"]): d for d in ext.bfcl_records(variant)}
    answers = {ext.bfcl_cluster(d["id"]) for d in ext.bfcl_records(variant, answers=True)}
    assert len(rows) == 200 and set(rows) == set(base) == answers
    for number, d in rows.items():
        assert d["path"] == base[number]["path"] and d["involved_classes"] == base[number]["involved_classes"]


def test_no_bfcl_starting_state_is_on_two_sides():
    need(ext.RAW_DIR / "bfcl_multi_turn")
    split = json.loads((ext.SPLIT_DIR / "bfcl_multi_turn.json").read_text())
    side = {c: p for p in ("train", "val", "test") for c in split[p]}
    sides = {}
    for variant in ext.BFCL_VARIANTS:  # the variants add no link of their own
        for d in ext.bfcl_records(variant):
            sides.setdefault(dump(d["initial_config"]), set()).add(side[ext.bfcl_cluster(d["id"])])
    assert all(len(v) == 1 for v in sides.values())
