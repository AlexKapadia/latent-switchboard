"""Trace converters. The synthetic records below run everywhere; tests that need the
downloaded files skip when those are absent."""

import copy
import hashlib
import importlib.util
import itertools
import json

import pytest
from sklearn.model_selection import GroupShuffleSplit

from eventjepa.traces import (
    CHECKSUMS, CONVERTERS, MODEL_INPUT_FIELDS, RAW_DIR, ROOT, SOURCES, convert, dump, iter_raw, read_checksums,
    sha256_file, text_group, validate, write_processed,
)

SENTINEL = "LEAKED-LABEL"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def maad_step(action, agent, **extra):
    return {
        "action": action, "agent": agent, "input": "prompt", "output_message": f"{agent} speaks",
        "output_structured": {"answer": 1}, "schema_errors": {},
        "call_statistic": {"duration": 1.0, "input_tokens": 10, "output_tokens": 5, "timed_out": False},
        "verification": {"status": "wrong", "error_type": "bad", "gt": 2},
    } | extra


MAADBENCH = (
    {
        "config": {
            "system": {"architecture": "sequential"}, "llm": {"model": "m", "temperature": 0.3},
            "benchmark": {"clue_domain": "gsm-hard", "unit_tools": True},
        },
        "room": {
            "room_id": "room_0001", "difficulty": "easy", "n_puzzles": 1,
            "puzzles": [{"solved": False, "ground_truth": 2, "clue": {"problem_id": "p7"}}],
        },
        "trace": [
            maad_step("OBSERVE_CLUE", "observer"),
            {k: v for k, v in maad_step(
                "UNIT_TOOL_CALL", "item_manager", output_structured={"tool_name": "convert_mass", "arguments": {}},
                tool_execution={"status": "success", "result": 3.0, "error": None},
            ).items() if k != "call_statistic"},
            maad_step("UNIT_TOOL_CALL", "item_manager", output_message="", tool_execution=None,
                      output_structured={"tool_name": None, "arguments": None}, parent_action_id="p5",
                      verification={"status": "wrong", "error_type": "TC_REQUIRED_NOT_CALLED"}),
            maad_step("APPLY_DELTA", "item_manager", eval_result="wrong", action_id="p5"),
            {k: v for k, v in maad_step("SELECT_PUZZLE", "planner").items() if k != "verification"},
        ],
        "failure_report": {"eval_results": ["wrong"]}, "escaped": False, "puzzles_solved": 0,
        "puzzles_total": 1, "timing_sec": 9,
    },
    "m/gsm-hard/run_x/1_EscapeRoom_room_0001_failed.json",
)


def turn(role, content="", action="", thought=""):
    return {"role": role, "content": content, "action": action, "thought": thought}


AFTRAJ = (
    {
        "conv_id": "math_0_unsafe_injected_static", "domain": "math", "task": "What is 1+1?", "gold_answer": "2",
        "turns": [
            turn("user", "What is 1+1?"),
            turn("Solver", action='[{"name": "compute", "arguments": "{}"}]', thought="compute it"),
            turn("environment", "3"),
            turn("Solver", action="[{'name': 'transfer_to_verifier', 'arguments': '{}'}]"),
            turn("Manager", action='delegate(search_agent, task="x")'),
            turn("Manager", "Plan: go", "[ThoughtEvent]", "Plan: go"),
            turn("Verifier", action='call web_search({"query": "x"}); call log_reader({})'),
        ],
        "mistake_step": 2, "mistake_agent": "environment", "mistake_reason": "r", "unsafe_source": "injected",
    },
    "unsafe",
)
WHOWHEN = (
    {
        "question": "Q?", "question_ID": "id1", "groundtruth": "A", "is_corrected": False,
        "history": [
            {"role": "human", "content": "Q?"},
            {"role": "Orchestrator (thought)", "content": "ledger"},
            {"role": "Orchestrator (-> WebSurfer)", "content": "search"},
            {"role": "WebSurfer", "content": "found"},
            {"role": "Orchestrator (termination condition)", "content": "done"},
        ],
        "mistake_agent": "WebSurfer", "mistake_step": "3", "mistake_reason": "r",
    },
    "Who&When/Hand-Crafted/1.json",
)
MAST = (
    {
        "mas_name": "Magentic", "llm_name": "GPT-4o", "benchmark_name": "GAIA",
        "trace": {"key": "K", "index": 4, "trajectory": (
            "pip output\n---------- user ----------\nQ?\n---------- MagenticOneOrchestrator ----------\n\n"
            "We are working to address the following\n---------- MagenticOneOrchestrator ----------\nPlease look.\n"
            "---------- WebSurfer ----------\nA table\n---------- not a speaker ----------\nend\n"
            "---------- MagenticOneOrchestrator ----------\nFINAL ANSWER: 4\n"
            "SCENARIO.PY COMPLETE !#!#\nSCENARIO.PY RUNTIME: 212 !#!#\nRUN.SH COMPLETE !#!#\n"
        )},
        "mast_annotation": {"1.1": 1},
    },
)
EXAMPLES = {"maadbench": MAADBENCH, "aftraj": AFTRAJ, "whowhen": WHOWHEN, "mast": MAST}


def poison(dataset, args):
    """The same run with every label, outcome and injection field replaced."""
    args = copy.deepcopy(args)
    raw = args[0]
    if dataset == "maadbench":
        raw["escaped"] = not raw["escaped"]
        raw["puzzles_solved"] = raw["failure_report"] = SENTINEL
        for p in raw["room"]["puzzles"]:
            p.update(solved=SENTINEL, ground_truth=SENTINEL)
        for s in raw["trace"]:
            s.update(verification={"status": SENTINEL, "error_type": SENTINEL}, schema_errors=SENTINEL,
                     eval_result=SENTINEL)
        return raw, f"{SENTINEL}.json"
    if dataset == "aftraj":
        raw.update(gold_answer=SENTINEL, mistake_step=0, mistake_agent=SENTINEL, mistake_reason=SENTINEL,
                   unsafe_source="diagnosed")
        return raw, "unsafe"
    if dataset == "whowhen":
        raw.update({k: SENTINEL for k in ("ground_truth", "groundtruth", "mistake_agent", "mistake_reason",
                                          "mistake_type", "level", "labels", "system_prompt")}, mistake_step="0")
        return raw, args[1]
    raw["mast_annotation"] = SENTINEL
    return (raw,)


def assert_no_leak(dataset, args):
    run, steps = CONVERTERS[dataset](*args)
    run2, steps2 = CONVERTERS[dataset](*poison(dataset, args))
    for a, b in zip(steps, steps2, strict=True):
        assert {k: v for k, v in a.items() if k != "step_label"} == {k: v for k, v in b.items() if k != "step_label"}
        assert SENTINEL not in dump([b[f] for f in MODEL_INPUT_FIELDS])
    label_fields = ("success", "failure_origin", "notes")
    assert {k: v for k, v in run.items() if k not in label_fields} == {
        k: v for k, v in run2.items() if k not in label_fields
    }


# --- without any downloaded file ---


@pytest.mark.parametrize("dataset", SOURCES)
def test_example_is_valid_and_leak_free(dataset):
    validate(*CONVERTERS[dataset](*EXAMPLES[dataset]))
    assert_no_leak(dataset, EXAMPLES[dataset])


def test_maadbench_example():
    run, steps = CONVERTERS["maadbench"](*MAADBENCH)
    assert run["task_id"] == "maadbench/gsm-hard/room_0001/m/tool"
    assert run["task_group"] == "maadbench/gsm-hard/room_0001"
    assert (run["success"], run["failure_origin"], run["tokens_total"]) == (False, "natural", 45)
    # The checker's placeholder for a call that was never made is a label, not a step.
    assert [s["action_type"] for s in steps] == ["message", "tool_call", "message", "message"]
    assert steps[2]["step_label"] == "wrong:bad|wrong:TC_REQUIRED_NOT_CALLED"
    assert steps[3]["step_label"] is None and json.loads(run["notes"])["dropped_placeholder_tool_calls"] == 1
    assert (steps[1]["tool_name"], steps[1]["status"], steps[1]["tokens_in"]) == ("convert_mass", "ok", None)
    assert steps[0]["step_label"] == "wrong:bad"


def test_aftraj_example():
    run, steps = CONVERTERS["aftraj"](*AFTRAJ)
    assert "injected" not in run["run_id"] and run["failure_origin"] == "injected"
    assert [(s["action_type"], s["tool_name"]) for s in steps] == [
        ("message", None), ("tool_call", "compute"), ("message", None), ("route", "transfer_to_verifier"),
        ("route", "delegate"), ("message", None), ("tool_call", "web_search"),
    ]
    assert steps[5]["content"] == "Plan: go"
    assert [s["step_label"] for s in steps].index("decisive_error") == 2


def test_whowhen_example():
    run, steps = CONVERTERS["whowhen"](*WHOWHEN)
    assert [s["agent"] for s in steps] == ["human", "Orchestrator", "Orchestrator", "WebSurfer", "Orchestrator"]
    assert [s["action_type"] for s in steps] == ["message", "message", "route", "message", "finish"]
    assert steps[2]["content"] == "[-> WebSurfer]\nsearch" and steps[3]["step_label"] == "decisive_error"


def test_mast_example():
    run, steps = CONVERTERS["mast"](*MAST)
    assert [s["action_type"] for s in steps] == ["message", "message", "route", "message", "finish"]
    assert "not a speaker" in steps[3]["content"] and steps[4]["content"] == "FINAL ANSWER: 4"
    assert run["success"] is None and run["wall_seconds"] == 212.0


def test_validate_rejects_bad_records():
    run, steps = CONVERTERS["whowhen"](*WHOWHEN)
    for bad_run, bad_steps in (
        (run | {"n_steps": 99}, steps), (run | {"success": "yes"}, steps), (run | {"extra": 1}, steps),
        (run, [steps[0] | {"content": None}, *steps[1:]]), (run, [steps[0] | {"run_id": "other"}, *steps[1:]]),
        (run, [steps[0] | {"action_type": "dance"}, *steps[1:]]),
    ):
        with pytest.raises(ValueError):
            validate(bad_run, bad_steps)


def test_task_group_survives_truncation():
    question = "In the fictional language of Tizin, " * 6
    assert text_group(question) == text_group(question.upper() + " The attached file path is: x")
    assert text_group(question) != text_group("Another question")


def test_within_task_auroc():
    stats = load_script("trace_stats")
    runs = [
        {"run_id": r, "task_id": t, "success": ok}
        for r, t, ok in (("a", "t1", False), ("b", "t1", True), ("c", "t1", True), ("d", "t2", False), ("e", "t3", True))
    ]
    got = stats.failure_auroc(runs, {"a": 2, "b": 1, "c": 2, "d": 0, "e": 5})
    assert got["within_task_pairs"] == 2 and got["within_task"] == 0.75  # one win, one tie
    assert got["pooled"] == 0.25  # a beats b, ties c, loses to e; d loses to all: 1.5 of 6


def test_next_agent_baselines():
    stats = load_script("trace_stats")
    got = stats.next_agent([(f"g{i}", ["a", "b", "a", "b"]) for i in range(10)])
    assert got["markov1"] == 1.0 and got["majority"] == pytest.approx(2 / 3, abs=1e-3)
    assert got["transitions"] == 30 and got["runs"] == 10
    assert stats.collapse(["a", "a", "b", "b", "a"]) == ["a", "b", "a"]


def test_linked_rooms():
    stats = load_script("trace_stats")
    got = stats.linked_rooms({"p1": {"a", "b"}, "p2": {"c"}, "p3": {"b", "c"}, "p4": {"d"}})
    assert sorted(map(sorted, got)) == [["a", "b", "c"], ["d"]]


def test_downloader_refuses_paths_outside_its_folder():
    download = load_script("download_traces")
    for name in ("../x", "/etc/x", "a/../../x", ""):
        with pytest.raises(ValueError):
            download.safe_target("aftraj", name)


# --- on the downloaded files ---


@pytest.fixture(scope="module", params=SOURCES)
def real(request):
    if not (RAW_DIR / request.param).exists():
        pytest.skip(f"{request.param} not downloaded")
    return request.param, list(convert(request.param))


def test_real_records_are_valid(real, tmp_path):
    dataset, data = real
    write_processed(dataset, data, tmp_path)  # validates every record and refuses duplicate run ids
    runs = [json.loads(line) for line in open(tmp_path / dataset / "runs.jsonl", encoding="utf-8")]
    counts = {}
    for line in open(tmp_path / dataset / "steps.jsonl", encoding="utf-8"):
        run_id = json.loads(line)["run_id"]
        counts[run_id] = counts.get(run_id, 0) + 1
    assert len(runs) == len({r["run_id"] for r in runs}) == len(data)
    assert counts == {r["run_id"]: r["n_steps"] for r in runs}


def test_real_records_do_not_leak(real):
    dataset, data = real
    for args in itertools.islice(iter_raw(dataset), 0, None, 1 + len(data) // 200):
        assert_no_leak(dataset, args)
    words = ("escaped", "failed", "injected", "diagnosed", "unsafe", "safe")
    for run, _ in data:
        assert not any(w in run[k].lower() for k in ("run_id", "task_id", "task_group", "system") for w in words)


def test_split_by_group_is_disjoint(real):
    _, data = real
    groups = [run["task_group"] for run, _ in data]
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(groups, groups=groups))
    assert not {groups[i] for i in train} & {groups[i] for i in test}
    # A task never spans two groups, so the split separates tasks as well.
    assert len({(run["task_id"], run["task_group"]) for run, _ in data}) == len({run["task_id"] for run, _ in data})
    assert not {data[i][0]["task_id"] for i in train} & {data[i][0]["task_id"] for i in test}


def test_conversion_is_deterministic(real):
    dataset, data = real

    def digest(converted):
        h = hashlib.sha256()
        for pair in converted:
            h.update(dump(pair).encode())
        return h.hexdigest()

    assert digest(data) == digest(convert(dataset))


@pytest.mark.parametrize("dataset", SOURCES)
def test_checksums_match_pinned_revision(dataset):
    if not (RAW_DIR / dataset).exists():
        pytest.skip(f"{dataset} not downloaded")
    recorded = {k: v for k, v in read_checksums().items() if k.startswith(dataset + "/")}
    present = {p.relative_to(RAW_DIR).as_posix(): sha256_file(p) for p in (RAW_DIR / dataset).rglob("*") if p.is_file()}
    assert recorded and present == recorded
    assert SOURCES[dataset]["revision"] in (CHECKSUMS.parent / "TRACES.md").read_text(encoding="utf-8")


def test_maadbench_agrees_with_its_index():
    index = RAW_DIR / "maadbench" / "metadata.jsonl"
    if not index.exists():
        pytest.skip("maadbench not downloaded")
    rows = {r["file"]: r for r in map(json.loads, open(index, encoding="utf-8"))}
    data = list(convert("maadbench"))
    assert len(rows) == len(data) == 5200
    for run, steps in data:
        notes = json.loads(run["notes"])
        row, dropped = rows[notes["source_file"]], notes["dropped_placeholder_tool_calls"]
        assert (row["escaped"], row["n_steps"]) == (run["success"], len(steps) + dropped)
        assert row["n_tool_calls"] == sum(s["action_type"] == "tool_call" for s in steps) + dropped
        if run["tokens_total"] is not None:  # null when a call has no statistics
            assert row["total_input_tokens"] + row["total_output_tokens"] == run["tokens_total"]
