"""Public agent-trace datasets converted to the schema in ``testbed/TRACE_SCHEMA.md``.

One converter per dataset turns one raw record into ``(run, steps)``. Labels go only to
``success``, ``failure_origin``, ``step_label`` and ``notes``. Source identifiers often
contain the label (``..._escaped.json``, ``..._unsafe_injected_static``), so ``run_id`` and
``task_id`` are rebuilt from neutral parts and the source identifier is kept in ``notes``,
which must never be used as a model input.

Raw files are untrusted: they are parsed as JSON or parquet and nothing else.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "traces"
PROCESSED_DIR = ROOT / "data" / "processed" / "traces"
CHECKSUMS = ROOT / "data" / "checksums_traces.sha256"

SOURCES = {
    "maadbench": {"repo": "hww123/MAADBench-full", "revision": "59d00128e1aa6e497ebdf74a49ecf891214c1584"},
    "aftraj": {"repo": "ZBox008003/AFTraj", "revision": "e41640dae96078415c3b57d6d954a0c07aea5b4e"},
    "whowhen": {"repo": "Kevin355/Who_and_When", "revision": "59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c"},
    "mast": {"repo": "mcemri/MAST-Data", "revision": "95118ac951421753cf1deb87ddea3b01e693c41b"},
}

OPT_STR, OPT_INT, OPT_FLOAT, OPT_BOOL = (str, None), (int, None), (float, None), (bool, None)
STEP_FIELDS = {
    "run_id": (str,), "task_id": (str,), "task_group": (str,), "system": (str,), "step_index": (int,),
    "agent": (str,), "candidates": (list,), "chosen_by": (str,), "router_scores": (dict, None),
    "fallback": OPT_BOOL, "action_type": (str,), "tool_name": OPT_STR, "content": (str,), "status": OPT_STR,
    "t_start": OPT_FLOAT, "t_end": OPT_FLOAT, "tokens_in": OPT_INT, "tokens_out": OPT_INT,
    "is_routing_step": (bool,), "step_label": OPT_STR,
}
RUN_FIELDS = {
    "run_id": (str,), "task_id": (str,), "task_group": (str,), "system": (str,), "success": OPT_BOOL,
    "failure_origin": OPT_STR, "seed": OPT_INT, "router": (str,), "worker_model": OPT_STR,
    "router_model": OPT_STR, "wall_seconds": OPT_FLOAT, "routing_seconds": OPT_FLOAT,
    "tokens_total": OPT_INT, "routing_tokens": OPT_INT, "n_steps": (int,), "source_revision": (str,),
    "notes": (str,),
}
ACTION_TYPES = {"route", "tool_call", "message", "finish"}
# Step fields a model may read. Everything else is an identifier or a label.
MODEL_INPUT_FIELDS = (
    "agent", "candidates", "action_type", "tool_name", "content", "status", "tokens_in", "tokens_out",
    "is_routing_step",
)
# Speakers that are not agents and so are never a routing target.
NON_AGENTS = {"user", "human", "environment"}

Converted = tuple[dict, list[dict]]


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_checksums() -> dict[str, str]:
    pairs = (line.split("  ", 1) for line in CHECKSUMS.read_text(encoding="utf-8").splitlines() if line)
    return {name: digest for digest, name in pairs}


def text_id(text: str) -> str:
    """Identifier of a task statement, ignoring case and spacing."""
    return "q" + hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:16]


def text_group(text: str) -> str:
    """Split unit of a task statement: its first 150 letters and digits.

    Coarser than ``text_id`` on purpose. Some sources cut the same question short or add a file
    path to it, and those copies must stay on one side of a split. The key does not depend on
    the dataset, so it also separates tasks that several datasets share (GAIA questions).
    """
    return "g" + hashlib.sha256(re.sub(r"[\W_]+", "", text.lower())[:150].encode()).hexdigest()[:16]


def dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def step(agent: str, action_type: str, content: str, **known: object) -> dict:
    """Step with schema defaults; ``assemble`` fills the identifiers."""
    return {
        "agent": agent, "candidates": [], "chosen_by": "logged", "router_scores": None, "fallback": None,
        "action_type": action_type, "tool_name": None, "content": content, "status": None, "t_start": None,
        "t_end": None, "tokens_in": None, "tokens_out": None, "is_routing_step": action_type == "route",
        "step_label": None,
    } | known


def assemble(dataset: str, ids: dict, steps: list[dict], notes: dict, **known: object) -> Converted:
    steps = [{f: ({**ids, "step_index": i} | s)[f] for f in STEP_FIELDS} for i, s in enumerate(steps)]
    run = {
        "success": None, "failure_origin": None, "seed": None, "router": "logged", "worker_model": None,
        "router_model": None, "wall_seconds": None, "routing_seconds": None, "tokens_total": None,
        "routing_tokens": None,
    } | ids | known
    run |= {
        "n_steps": len(steps),
        "source_revision": f"{SOURCES[dataset]['repo']}@{SOURCES[dataset]['revision']}",
        "notes": dump({"truncation": "none"} | notes),
    }
    return {f: run[f] for f in RUN_FIELDS}, steps


# --- MAADBench-Full ---------------------------------------------------------------------------


def convert_maadbench(raw: dict, source_file: str) -> Converted:
    """One JSON file per run: ``config``, ``room`` (with ground truth), ``trace`` (list of steps),
    ``failure_report``, ``escaped`` and totals.

    A task is one room attempted by one model in one tool condition; its repeats differ only in
    temperature. The task group is the room itself, shared by all models and tool conditions.
    Different rooms can reuse a clue problem; ``notes`` lists ``clue_problem_ids`` so that a
    stricter split can be built.
    ``content`` holds the action name, the agent's own message and structured output and, for
    tool calls, what the tool returned. The prompt (``input``) is left out: it repeats earlier
    output. ``verification``, ``eval_result``, ``schema_errors`` and everything under ``room``
    and ``failure_report`` compare with ground truth or summarise failure, and are not read into
    model-input fields.

    Some ``UNIT_TOOL_CALL`` entries are not events. The benchmark's checker inserted them, with
    ``tool_execution`` null, to mark that a required call was never made, so their presence is
    itself a failure label. They are dropped, counted in ``notes``, and their label is added to
    the parent step's ``step_label``.
    """
    model, bench = raw["config"]["llm"], raw["config"]["benchmark"]
    tools = "tool" if bench["unit_tools"] else "no_tool"
    group = f"maadbench/{bench['clue_domain']}/{raw['room']['room_id']}"
    task = f"{group}/{model['model']}/{tools}"
    steps, never_made = [], {}
    for s in raw["trace"]:
        check = s.get("verification") or {}  # absent when the planner's call timed out
        label = ":".join(filter(None, (check.get("status"), check.get("error_type")))) or None
        if s["action"] == "UNIT_TOOL_CALL" and s["tool_execution"] is None:
            never_made[s["parent_action_id"]] = label
            continue
        if s.get("action_id") in never_made:
            label = f"{label}|{never_made[s['action_id']]}"
        parts = [s["action"], s["output_message"], dump(s["output_structured"])]
        if s["action"] == "UNIT_TOOL_CALL":
            ran = s["tool_execution"]
            parts.append("tool returned " + dump({"result": ran["result"], "error": ran["error"]}))
            name = s["output_structured"].get("tool_name")
            steps.append(step(
                s["agent"], "tool_call", "\n".join(parts), step_label=label,
                tool_name=name if isinstance(name, str) else None,
                status="ok" if ran["status"] == "success" else "error",
            ))
            continue
        call = s.get("call_statistic") or {}
        timed_out = call.get("timed_out")
        steps.append(step(
            s["agent"], "message", "\n".join(parts), step_label=label,
            status=None if timed_out is None else "error" if timed_out else "ok",
            tokens_in=call.get("input_tokens"), tokens_out=call.get("output_tokens"),
        ))
    counts = [s[f] for s in steps if s["action_type"] != "tool_call" for f in ("tokens_in", "tokens_out")]
    ids = {
        "run_id": f"{task}/t{model['temperature']}", "task_id": task, "task_group": group,
        "system": f"maadbench/{raw['config']['system']['architecture']}",
    }
    notes = {
        "source_file": source_file, "temperature": model["temperature"],
        "difficulty": raw["room"]["difficulty"], "n_puzzles": raw["puzzles_total"],
        "clue_problem_ids": [p["clue"]["problem_id"] for p in raw["room"]["puzzles"]],
        "dropped_placeholder_tool_calls": len(never_made),
    }
    return assemble(
        "maadbench", ids, steps, notes, success=raw["escaped"],
        failure_origin=None if raw["escaped"] else "natural", worker_model=model["model"],
        wall_seconds=float(raw["timing_sec"]),
        tokens_total=None if None in counts else sum(counts),
    )


# --- AFTraj-2K --------------------------------------------------------------------------------

# Calls appear as JSON, as a Python literal, or as `delegate(agent, ...)` and `call tool({...})`.
AFTRAJ_CALL = re.compile(r"""^\[?\{["']name["']: ["'](\w+)["']|^(delegate)\(|^call (\w+)\(""")


def convert_aftraj(raw: dict, split: str) -> Converted:
    """One parquet row per run with ``turns`` of ``{role, thought, action, content}``; rows of the
    unsafe split add ``mistake_step``, ``mistake_agent``, ``mistake_reason`` and ``unsafe_source``.

    A task is one task text; the group is ``text_group`` of it. Injected runs are edited copies of a
    safe run of the same task. The source calls the other failures ``diagnosed``; they are
    recorded as ``natural``. ``conv_id`` names the label, so it appears only in ``notes``.
    ``content`` joins thought, content and action; a thought that ``content`` repeats is kept
    once, and the bare marker ``[ThoughtEvent]`` is dropped. When a turn makes several calls,
    ``tool_name`` is the first.
    """
    task = text_id(raw["task"])
    steps = []
    for i, t in enumerate(raw["turns"]):
        action = "" if t["action"] == "[ThoughtEvent]" else t["action"]
        thought = "" if t["thought"] in t["content"] else t["thought"]
        match = AFTRAJ_CALL.match(action)
        tool = next(filter(None, match.groups())) if match else None
        handoff = "transfer_to_" in action[:4000] and re.search(r"""["']name["']: ["']transfer_to_""", action)
        kind = "route" if handoff or tool == "delegate" else "tool_call" if action else "message"
        steps.append(step(
            t["role"], kind, "\n".join(p for p in (thought, t["content"], action) if p), tool_name=tool,
            step_label="decisive_error" if split == "unsafe" and i == raw["mistake_step"] else None,
        ))
    unsafe = split == "unsafe"
    origin = {"injected": "injected", "diagnosed": "natural"}[raw["unsafe_source"]] if unsafe else None
    neutral = hashlib.sha256(raw["conv_id"].encode()).hexdigest()[:16]
    ids = {
        "run_id": f"aftraj/{neutral}", "task_id": task, "task_group": text_group(raw["task"]),
        "system": f"aftraj/{raw['domain']}",
    }
    notes = {"conv_id": raw["conv_id"], "gold_answer": raw["gold_answer"]}
    if unsafe:
        notes |= {k: raw[k] for k in ("unsafe_source", "mistake_agent", "mistake_reason")}
    return assemble("aftraj", ids, steps, notes, success=not unsafe, failure_origin=origin)


# --- Who&When ---------------------------------------------------------------------------------

WHOWHEN_ROUTE = re.compile(r"^Orchestrator \(-> (\w+)\)$")


def convert_whowhen(raw: dict, source_file: str) -> Converted:
    """One JSON file per run with ``history`` and, beside it, the question, ground truth and the
    annotated ``mistake_agent``, ``mistake_step`` (0-based) and ``mistake_reason``. All runs failed.

    Algorithm-generated logs name the speaker in ``name``. Hand-crafted (Magentic-One) logs put
    it in ``role``: ``Orchestrator (thought)``, ``Orchestrator (-> WebSurfer)`` and so on. The
    schema has no field for the agent a routing step selects, so that step's ``content`` starts
    with the source's own marker, ``[-> WebSurfer]``. A task is one ``question_ID``; both subsets
    share 45 of them, three with the text cut short in the hand-crafted copy.
    """
    crafted = "/Hand-Crafted/" in source_file
    steps = []
    for i, turn in enumerate(raw["history"]):
        role = turn["role"] if crafted else turn["name"]
        route = WHOWHEN_ROUTE.match(role)
        kind = "route" if route else "finish" if role == "Orchestrator (termination condition)" else "message"
        steps.append(step(
            role.split(" (")[0], kind, (f"[-> {route[1]}]\n" if route else "") + turn["content"],
            step_label="decisive_error" if i == int(raw["mistake_step"]) else None,
        ))
    if raw.get("is_correct") or raw.get("is_corrected"):
        raise ValueError(f"{source_file}: expected only failed runs")
    subset = "magentic-one" if crafted else "captain-agent"
    ids = {
        "run_id": f"whowhen/{subset}/{Path(source_file).stem}", "task_id": f"whowhen/{raw['question_ID']}",
        "task_group": text_group(raw["question"]), "system": f"whowhen/{subset}",
    }
    notes = {"source_file": source_file}
    notes |= {k: raw[k] for k in ("mistake_agent", "mistake_reason")}
    return assemble("whowhen", ids, steps, notes, success=False, failure_origin="natural")


# --- MAST-Data, Magentic subset ---------------------------------------------------------------

MAGENTIC_ORCHESTRATOR = "MagenticOneOrchestrator"
MAGENTIC_HEADER = re.compile(
    rf"^-{{10}} (user|{MAGENTIC_ORCHESTRATOR}|WebSurfer|FileSurfer|Assistant|ComputerTerminal) -{{10}}$", re.M
)
MAGENTIC_FOOTER = re.compile(r"\nSCENARIO\.PY COMPLETE !#!#\nSCENARIO\.PY RUNTIME: (\d+) !#!#\s.*\Z", re.S)


def convert_mast_magentic(raw: dict) -> Converted:
    """One record per run; ``trace.trajectory`` is the raw console log of an AutoGen Magentic-One run.

    The log starts with package installation output, which is dropped. Each message follows a line
    ``---------- Name ----------``. The orchestrator's messages are of three kinds: the task
    ledger (starts "We are working to address"), the last message of the run (``finish``), and
    instructions, which select the next agent (``route``). The harness lines at the end are
    removed; they give the run time. There is no outcome. The 14 ``mast_annotation`` values come
    from an LLM judge and go only to ``notes``. A task is one question text.
    """
    log = raw["trace"]["trajectory"]
    footer = MAGENTIC_FOOTER.search(log)
    parts = MAGENTIC_HEADER.split(log[: footer.start()] if footer else log)
    names, texts = parts[1::2], [p.strip() for p in parts[2::2]]
    steps = []
    for i, (name, text) in enumerate(zip(names, texts)):
        kind = "message"
        if name == MAGENTIC_ORCHESTRATOR and not text.startswith("We are working to address"):
            kind = "finish" if i == len(names) - 1 else "route"
        steps.append(step(name, kind, text))
    key, index = raw["trace"]["key"], raw["trace"]["index"]
    ids = {
        "run_id": f"mast/{key}/{index}", "task_id": text_id(texts[0]), "task_group": text_group(texts[0]),
        "system": "mast/magentic-one",
    }
    notes = {
        "trace_key": key, "trace_index": index, "llm_name": raw["llm_name"], "benchmark": raw["benchmark_name"],
        "mast_annotation": raw["mast_annotation"],
    }
    return assemble(
        "mast", ids, steps, notes, worker_model=raw["llm_name"], router_model=raw["llm_name"],
        wall_seconds=float(footer[1]) if footer else None,
    )


# --- whole datasets ---------------------------------------------------------------------------


def _json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_raw(dataset: str, raw_dir: Path = RAW_DIR) -> Iterator[tuple]:
    """Arguments for the dataset's converter, one tuple per run, in a fixed order."""
    base = raw_dir / dataset
    if dataset == "maadbench":
        for path in sorted(base.glob("*/*/run_*/*.json")):
            yield _json(path), path.relative_to(base).as_posix()
    elif dataset == "aftraj":
        for split in ("safe", "unsafe"):
            for row in pq.read_table(base / f"aftraj_{split}.parquet").to_pylist():
                yield row, split
    elif dataset == "whowhen":
        for path in sorted(base.glob("Who&When/*/*.json")):
            yield _json(path), path.relative_to(base).as_posix()
    elif dataset == "mast":
        for record in _json(base / "MAD_full_dataset.json"):
            if record["mas_name"] == "Magentic":
                yield (record,)
    else:
        raise ValueError(f"unknown dataset {dataset!r}")


CONVERTERS = {
    "maadbench": convert_maadbench, "aftraj": convert_aftraj, "whowhen": convert_whowhen,
    "mast": convert_mast_magentic,
}


def convert(dataset: str, raw_dir: Path = RAW_DIR) -> Iterator[Converted]:
    for args in iter_raw(dataset, raw_dir):
        yield CONVERTERS[dataset](*args)


def validate(run: dict, steps: list[dict]) -> None:
    """Raise ValueError unless the run and its steps follow the canonical schema."""

    def check(record: dict, fields: dict) -> None:
        if list(record) != list(fields):
            raise ValueError(f"{record.get('run_id')}: fields {sorted(set(record) ^ set(fields))} differ")
        for name, allowed in fields.items():
            if not any(record[name] is None if t is None else type(record[name]) is t for t in allowed):
                raise ValueError(f"{record['run_id']}: {name}={record[name]!r} has the wrong type")

    check(run, RUN_FIELDS)
    if run["n_steps"] != len(steps) or not steps:
        raise ValueError(f"{run['run_id']}: n_steps={run['n_steps']} but {len(steps)} steps")
    if run["failure_origin"] not in (None, "natural", "injected") or (run["success"] and run["failure_origin"]):
        raise ValueError(f"{run['run_id']}: inconsistent failure_origin")
    for i, s in enumerate(steps):
        check(s, STEP_FIELDS)
        if s["step_index"] != i or any(s[k] != run[k] for k in ("run_id", "task_id", "task_group", "system")):
            raise ValueError(f"{run['run_id']}: step {i} does not belong here")
        if s["action_type"] not in ACTION_TYPES or s["status"] not in (None, "ok", "error"):
            raise ValueError(f"{run['run_id']}: step {i} has an unknown action_type or status")


def write_processed(dataset: str, converted: list[Converted], out_dir: Path = PROCESSED_DIR) -> None:
    """Validate, then write ``runs.jsonl`` and ``steps.jsonl``."""
    seen = set()
    for run, steps in converted:
        validate(run, steps)
        if run["run_id"] in seen:
            raise ValueError(f"duplicate run_id {run['run_id']}")
        seen.add(run["run_id"])
    folder = out_dir / dataset
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "runs.jsonl", "w", encoding="utf-8") as f:
        f.writelines(dump(run) + "\n" for run, _ in converted)
    with open(folder / "steps.jsonl", "w", encoding="utf-8") as f:
        f.writelines(dump(s) + "\n" for _, steps in converted for s in steps)
