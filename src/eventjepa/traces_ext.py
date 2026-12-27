"""Extended agent-side data (PREREGISTRATION.md 12.3), converted to ``testbed/TRACE_SCHEMA.md``.

Three public sources, pinned in ``SOURCES``:

* ``swe_openhands``: Nebius SWE-rebench OpenHands trajectories, for H5.
* ``workbench_published``: the WorkBench authors' published runs, for H2 offline.
* ``bfcl_multi_turn``: BFCL multi-turn data files, for the second live benchmark (read only here).

The conventions are those of ``eventjepa.traces``: labels go only to ``success``,
``failure_origin``, ``step_label`` and ``notes``; ``MODEL_INPUT_FIELDS`` lists what a model may
read; no text is truncated. Test parts are written to files of their own and are returned only
with ``confirmatory=True``, which adds a line to ``results/TEST_ACCESS.md``.

Raw files are untrusted. They are read as parquet, CSV or JSON. The WorkBench files hold Python
literals; those are parsed with ``ast`` into a syntax tree and never evaluated as code.
"""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import io
import json
import subprocess
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from eventjepa import traces
from eventjepa.router import FINISH
from eventjepa.traces import CHECKSUMS, ROOT, RUN_FIELDS, Converted, dump, read_checksums, sha256_file, step

__all__ = ["CHECKSUMS", "read_checksums", "sha256_file"]

RAW_DIR = ROOT / "data" / "raw" / "traces_ext"
PROCESSED_DIR = ROOT / "data" / "processed" / "traces_ext"
SPLIT_DIR = ROOT / "configs" / "splits"
TESTBED_SPLIT = ROOT / "testbed" / "splits.json"
ACCESS_LOG = ROOT / "results" / "TEST_ACCESS.md"
CHECKSUM_PREFIX = "traces_ext"

SOURCES = {
    "swe_openhands": {"host": "huggingface", "repo": "nebius/SWE-rebench-openhands-trajectories",
                      "revision": "35455389ab51bf5e2306bfd436ef72d0f98bf882"},
    "workbench_published": {"host": "github", "repo": "olly-styles/WorkBench",
                            "revision": "49c7dfd00c03d384ec59ea57374f50b766aa5613"},
    "bfcl_multi_turn": {"host": "github", "repo": "ShishirPatil/gorilla",
                        "revision": "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"},
}

# The schema of the live testbed: as in ``traces``, plus the optional field ``selected``.
STEP_FIELDS = traces.STEP_FIELDS | {"selected": (str, None)}
# ``selected`` may be read as history (earlier routing steps), like ``content`` of those steps.
MODEL_INPUT_FIELDS = (*traces.MODEL_INPUT_FIELDS, "selected")


def assemble(dataset: str, ids: dict, steps: list[dict], notes: dict, **known: object) -> Converted:
    """``traces.assemble`` for the sources of this module, with ``selected`` on every step."""
    steps = [
        {f: ({"selected": None} | ids | {"step_index": i} | s)[f] for f in STEP_FIELDS} for i, s in enumerate(steps)
    ]
    run = dict.fromkeys(RUN_FIELDS) | {"router": "logged"} | ids | known | {
        "n_steps": len(steps),
        "source_revision": f"{SOURCES[dataset]['repo']}@{SOURCES[dataset]['revision']}",
        "notes": dump({"truncation": "none"} | notes),
    }
    return run, steps


def validate(run: dict, steps: list[dict]) -> None:
    """Raise ValueError unless the run follows the canonical schema, ``selected`` included."""
    for s in steps:
        if list(s) != list(STEP_FIELDS):
            raise ValueError(f"{run['run_id']}: fields {sorted(set(s) ^ set(STEP_FIELDS))} differ")
        if (s["selected"] is not None) != s["is_routing_step"]:
            raise ValueError(f"{run['run_id']}: selected must be set on routing steps and only there")
    traces.validate(run, [{f: s[f] for f in traces.STEP_FIELDS} for s in steps])


def log_test_access(what: str, purpose: str) -> None:
    """Append one line to the test-split access log."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    clean = " ".join(purpose.replace("|", "/").split())
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    with open(ACCESS_LOG, "a", encoding="utf-8") as f:
        f.write(f"| {now} | `eventjepa.traces_ext` at commit {commit} | {what} | {clean} | Confirmatory read |\n")


def _guard(what: str, part: str, confirmatory: bool, purpose: str) -> None:
    if part != "test":
        return
    if not confirmatory:
        raise PermissionError(f"{what}: the test part is confirmatory data; pass confirmatory=True and a purpose")
    if not purpose.strip():
        raise ValueError("a confirmatory read needs a purpose for results/TEST_ACCESS.md")
    log_test_access(f"Test part of {what}", purpose)


# --- WorkBench authors' published runs --------------------------------------------------------

# Copies of testbed constants (tests check that they are equal): this package does not import
# the testbed, which imports this package.
DOMAINS = ("analytics", "calendar", "customer_relationship_manager", "project_management", "email")
CANDIDATES = (*DOMAINS, FINISH)
DOMAIN_ALIASES = {"crm": "customer_relationship_manager"}
ERROR_MARKS = ("not provided", "not found", "not valid", "Invalid ", "Missing ", "must be one of",
               "Please provide", "No search parameters", "No employee found")
WB_RUN_GROUP = "revisited_2026"
WB_ITEMS = "data/results/item_level_results.csv.gz"
WB_FILES = ("runs", "steps", "decisions")
FINAL_ANSWER = "Final Answer"


def read_csv_gz(path: Path) -> list[dict]:
    csv.field_size_limit(1 << 30)
    with gzip.open(path, "rb") as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline="")))


def template_parts() -> dict[str, tuple[str, str]]:
    """SHA-256 of a template text -> (template identifier, part), from ``testbed/splits.json``."""
    split = json.loads(TESTBED_SPLIT.read_text(encoding="utf-8"))
    return {digest: (group, split["assignment"][group]) for group, digest in split["template_sha256"].items()}


def locate_template(row: dict, parts: dict[str, tuple[str, str]]) -> tuple[str, str]:
    """(template identifier, part) of a published row. A template that is not in the split fails."""
    return parts[hashlib.sha256(row["base_template"].encode()).hexdigest()]


def parse_call(text: str) -> tuple[str, dict]:
    """``calendar.search_events.func(query="x")`` -> (``calendar.search_events``, arguments)."""
    call = ast.parse(text, mode="eval").body
    if not isinstance(call, ast.Call) or call.args:
        raise ValueError("not a call with keyword arguments")
    return ast.unparse(call.func).removesuffix(".func"), {k.arg: ast.literal_eval(k.value) for k in call.keywords}


def parse_response(text: str) -> tuple[list[tuple[str, str]], str]:
    """(tool, result) of every tool call, and the final answer, from the repr in ``full_response``."""
    if not text:
        return [], ""
    fields = {k.arg: k.value for k in ast.parse(text, mode="eval").body.keywords}
    calls = []
    for item in fields["trace"].elts:
        seen = {k.arg: k.value for k in item.keywords}
        calls.append((ast.literal_eval(seen["action"]), str(ast.literal_eval(seen["observation"]))))
    if calls and calls[-1][0] == FINAL_ANSWER:
        calls.pop()
    return calls, str(ast.literal_eval(fields["output"]))


def call_status(result: str) -> str:
    """The rule of ``testbed.workbench.call_tool``."""
    return "error" if any(m in result[:200] for m in ERROR_MARKS) and result[:1] not in "[{" else "ok"


def domain_turns(domains: list[str]) -> tuple[list[tuple[str, list[int]]], list[int]]:
    """Merge consecutive calls to one specialist domain into turns.

    Returns the turns as (domain, call positions) and the calls that belong to no turn. A call
    whose prefix is none of the five domains cannot be a routing choice: ``company_directory``
    is a tool that every specialist of the live testbed holds, and the rest are malformed tool
    names. Such a call joins the turn that follows it, so it is never shown before the choice
    it leads to; at the end of a run it joins the last turn. It does not split a turn.
    """
    turns: list[tuple[str, list[int]]] = []
    waiting: list[int] = []
    for i, domain in enumerate(domains):
        if domain not in DOMAINS:
            waiting.append(i)
            continue
        if not turns or turns[-1][0] != domain:
            turns.append((domain, []))
        turns[-1][1].extend([*waiting, i])
        waiting = []
    if turns:
        turns[-1][1].extend(waiting)
        waiting = []
    return turns, waiting


def needed_domains(row: dict) -> tuple[str, ...]:
    """``testbed.system.oracle_order``: the declared domains, or none if no action is required."""
    if not ast.literal_eval(row["ground_truth_actions"]):
        return ()
    declared = {DOMAIN_ALIASES.get(d, d) for d in ast.literal_eval(row["task_domains"])}
    if declared - set(DOMAINS):
        raise ValueError(f"unknown domains {sorted(declared - set(DOMAINS))}")
    return tuple(d for d in DOMAINS if d in declared)


def acceptable_choices(route: Iterable[str], needed: Iterable[str]) -> list[list[str]]:
    """Section 5 label of every decision in ``route``: needed specialists without a turn so far,
    or FINISH when none remain. Agrees with ``testbed.analysis._step_accuracy``."""
    left, out = list(needed), []
    for choice in route:
        out.append(list(left) or [FINISH])
        left = [d for d in left if d != choice]
    return out


def convert_workbench(row: dict, detail: dict, group: str) -> tuple[dict, list[dict], list[dict]]:
    """One published run -> (run, steps, decisions).

    ``row`` comes from the item-level file, ``detail`` is the same task in the model's own file.
    The steps are those of our live traces: a routing step per turn, one ``tool_call`` step per
    call with arguments and result, and a finishing step. A run that ended in an error did not
    choose to finish, so it has no finishing step and no decision there, like a live run stopped
    at the step cap.

    A decision record points into the steps: the state is the task text and the steps before
    ``state_steps`` (see ``decision_state``). ``acceptable`` and ``is_acceptable`` are labels.
    """
    if row["task"] != detail["task"] or row["predicted_actions"] != detail["function_calls"]:
        raise ValueError(f"{row['results_file']}: rows do not match for {row['task_id']}")
    calls = [parse_call(a) for a in ast.literal_eval(row["predicted_actions"])]
    logged, answer = parse_response(detail["full_response"])
    if [name for name, _ in calls] != [name for name, _ in logged]:
        raise ValueError(f"{row['results_file']}: calls and results differ for {row['task_id']}")
    turns, loose = domain_turns([name.split(".")[0] for name, _ in calls])

    steps: list[dict] = []
    known = {"candidates": list(CANDIDATES)}

    def choose(choice: str) -> None:
        kind = "finish" if choice == FINISH else "route"
        steps.append(step("router", kind, choice, **known, selected=choice) | {"is_routing_step": True})

    for domain, members in turns:
        choose(domain)
        for i in members:
            (name, arguments), (_, result) = calls[i], logged[i]
            steps.append(step(domain, "tool_call", json.dumps({"arguments": arguments, "result": result}),
                              **known, tool_name=name, status=call_status(result)))
    if not row["error"]:
        choose(FINISH)

    task = {"task_id": row["task_id"], "task_group": group}
    ids = {"run_id": f"workbench_published/{row['model']}/{row['task_id']}", **task,
           "system": "workbench/published-single-agent"}
    success = {"True": True, "False": False}[row["correct"]]
    notes = {
        "results_file": row["results_file"], "error": row["error"] or None, "final_answer": answer,
        "needed": list(needed_domains(row)), "ground_truth_actions": ast.literal_eval(row["ground_truth_actions"]),
        "unwanted_side_effects": row["unwanted_side_effects"] == "True",
        "calls_outside_any_turn": [[calls[i][0], logged[i][1]] for i in loose],
    }
    run, steps = assemble("workbench_published", ids, steps, notes, success=success,
                          failure_origin=None if success else "natural", worker_model=row["model"])
    positions = [s["step_index"] for s in steps if s["is_routing_step"]]
    route = [steps[p]["selected"] for p in positions]
    decisions = [
        {"run_id": run["run_id"], **task, "model": row["model"], "decision_index": n, "task_text": row["task"],
         "state_steps": p, "candidates": list(CANDIDATES), "chosen": c, "acceptable": ok, "is_acceptable": c in ok}
        for n, (p, c, ok) in enumerate(zip(positions, route, acceptable_choices(route, needed_domains(row))))
    ]
    return run, steps, decisions


def decision_state(decision: dict, steps: list[dict]) -> dict:
    """What a router may see at a decision: the task text and the earlier turns, no label."""
    turns: list[dict] = []
    for s in steps[: decision["state_steps"]]:
        if s["is_routing_step"]:
            turns.append({"agent": s["selected"], "calls": []})
        else:
            turns[-1]["calls"].append({"name": s["tool_name"], "status": s["status"], **json.loads(s["content"])})
    return {"text": decision["task_text"], "turns": turns, "candidates": decision["candidates"]}


def iter_workbench(raw_dir: Path = RAW_DIR) -> Iterator[tuple[str, dict, dict, str]]:
    """(part, item row, detail row, template identifier) of every run in ``revisited_2026``."""
    base, parts = raw_dir / "workbench_published", template_parts()
    by_file: dict[str, list[dict]] = {}
    for row in read_csv_gz(base / WB_ITEMS):
        if row["run_group"] == WB_RUN_GROUP:
            by_file.setdefault(row["results_file"], []).append(row)
    for name in sorted(by_file):
        for row, detail in zip(by_file[name], read_csv_gz(base / name), strict=True):
            group, part = locate_template(row, parts)
            yield part, row, detail, group


def write_workbench(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> dict[str, int]:
    """Write ``dev_*.jsonl`` (training and validation templates) and ``test_*.jsonl``.

    Returns the number of runs per part, which is all that is reported about the test part.
    """
    folder = out_dir / "workbench_published"
    folder.mkdir(parents=True, exist_ok=True)
    counts, seen = {"train": 0, "validation": 0, "test": 0}, set()
    files = {(side, kind): open(folder / f"{side}_{kind}.jsonl", "w", encoding="utf-8")
             for side in ("dev", "test") for kind in WB_FILES}
    try:
        for part, row, detail, group in iter_workbench(raw_dir):
            run, steps, decisions = convert_workbench(row, detail, group)
            if steps:  # an error before the first tool call leaves a run without steps
                validate(run, steps)
            if run["run_id"] in seen:
                raise ValueError(f"duplicate run_id {run['run_id']}")
            seen.add(run["run_id"])
            counts[part] += 1
            side = "test" if part == "test" else "dev"
            for kind, records in zip(WB_FILES, ([run], steps, decisions)):
                files[side, kind].writelines(dump(r) + "\n" for r in records)
    finally:
        for f in files.values():
            f.close()
    return counts


def load_workbench(part: str, kind: str = "decisions", *, confirmatory: bool = False, purpose: str = "",
                   out_dir: Path = PROCESSED_DIR) -> list[dict]:
    """Records of ``kind`` (``runs``, ``steps`` or ``decisions``) for one part.

    ``part`` is ``train``, ``validation`` or ``test``. The test part needs ``confirmatory=True``
    and a ``purpose``, and every such call is logged.
    """
    if part not in ("train", "validation", "test") or kind not in WB_FILES:
        raise ValueError(f"unknown part or kind: {part!r}, {kind!r}")
    _guard(f"the WorkBench published runs ({kind})", part, confirmatory, purpose)
    side = "test" if part == "test" else "dev"
    allowed = {group for group, p in template_parts().values() if p == part}
    with open(out_dir / "workbench_published" / f"{side}_{kind}.jsonl", encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r["task_group"] in allowed]


# --- Nebius SWE-rebench OpenHands trajectories ------------------------------------------------

SWE_PARTS = ("train", "val", "test")
SWE_COLUMNS = ["trajectory_id", "instance_id", "repo", "trajectory", "model_patch", "exit_status", "resolved",
               "gen_tests_correct", "pred_passes_gen_tests"]
SWE_LABEL_COLUMNS = ("model_patch", "exit_status", "resolved", "gen_tests_correct", "pred_passes_gen_tests")
SWE_AGENT = "openhands"
_ARROW = {str: pa.string(), int: pa.int64(), float: pa.float64(), bool: pa.bool_(), dict: pa.string(),
          list: pa.list_(pa.string())}
STEP_SCHEMA = pa.schema([(name, _ARROW[kinds[0]]) for name, kinds in STEP_FIELDS.items()])
RUN_SCHEMA = pa.schema([(name, _ARROW[kinds[0]]) for name, kinds in RUN_FIELDS.items()])


def convert_swe(raw: dict) -> Converted:
    """One parquet row per run; ``trajectory`` is the message list of one OpenHands conversation.

    One step is one assistant message together with the result of its tool call, as in the live
    testbed and in MAADBench, so k steps are k actions of the agent (2k messages). ``content``
    is the assistant's text, the call with its arguments as logged, and the tool's reply. A
    message with several calls gives one step per call; the text goes to the first. Later user
    messages (replies of the scaffold) are steps of agent ``user``.

    The system prompt and the first user message (the issue) are not steps: they are the task,
    identical for its runs (``swe_task_text``). ``finish`` calls have action type ``finish``.
    ``status`` is null because the source has no such field. The last call of a run stopped at
    the iteration limit has no reply. The five outcome columns go to ``success`` and ``notes``.
    """
    messages = raw["trajectory"]
    if [m["role"] for m in messages[:2]] != ["system", "user"]:
        raise ValueError(f"{raw['trajectory_id']}: unexpected opening messages")
    steps: list[dict] = []
    open_calls: dict[str, dict] = {}
    for m in messages[2:]:
        text = m["content"] or ""
        if m["role"] == "assistant":
            for n, call in enumerate(m["tool_calls"] or []):
                name, arguments = call["function"]["name"], call["function"]["arguments"]
                parts = [text] * (n == 0 and bool(text)) + [f"call {name} {arguments}"]
                steps.append(step(SWE_AGENT, "finish" if name == "finish" else "tool_call", "\n".join(parts),
                                  tool_name=name))
                open_calls[call["id"]] = steps[-1]
            if not m["tool_calls"]:
                steps.append(step(SWE_AGENT, "message", text))
        elif m["role"] == "tool":
            open_calls.pop(m["tool_call_id"])["content"] += f"\ntool returned {text}"
        elif m["role"] == "user":
            steps.append(step("user", "message", text))
        else:
            raise ValueError(f"{raw['trajectory_id']}: unexpected role {m['role']!r}")
    ids = {"run_id": f"swe_openhands/{raw['trajectory_id']}", "task_id": f"swe_openhands/{raw['instance_id']}",
           "task_group": f"swe_openhands/{raw['repo']}", "system": "swe_openhands/openhands-0.54.0"}
    success = {0: False, 1: True}[raw["resolved"]]
    notes = {k: raw[k] for k in ("exit_status", "model_patch", "gen_tests_correct", "pred_passes_gen_tests")}
    return assemble("swe_openhands", ids, steps, notes, success=success,
                    failure_origin=None if success else "natural", worker_model="Qwen3-Coder-480B-A35B-Instruct")


def swe_task_text(raw: dict) -> tuple[str, str]:
    """(system prompt, first user message)."""
    return raw["trajectory"][0]["content"], raw["trajectory"][1]["content"]


def iter_swe(raw_dir: Path = RAW_DIR, batch_size: int = 32) -> Iterator[dict]:
    """Rows of the parquet file in file order, a few at a time (the text is about 17 GB in all)."""
    source = pq.ParquetFile(raw_dir / "swe_openhands" / "trajectories.parquet", pre_buffer=False, buffer_size=1 << 20)
    for batch in source.iter_batches(batch_size=batch_size, columns=SWE_COLUMNS, use_threads=False):
        yield from batch.to_pylist()


def swe_parts() -> dict[str, str]:
    """``task_group`` -> part."""
    split = json.loads((SPLIT_DIR / "swe_openhands.json").read_text(encoding="utf-8"))
    return {f"swe_openhands/{repo}": part for part in SWE_PARTS for repo in split[part]}


def swe_file(part: str, kind: str, out_dir: Path = PROCESSED_DIR) -> Path:
    return out_dir / "swe_openhands" / f"{part}_{kind}.parquet"


class SweWriter:
    """Writes ``<part>_runs.parquet`` and ``<part>_steps.parquet`` with bounded memory."""

    BUFFER_CHARS = 100_000_000

    def __init__(self, out_dir: Path = PROCESSED_DIR):
        swe_file("train", "runs", out_dir).parent.mkdir(parents=True, exist_ok=True)
        self.out_dir, self.parts, self.seen = out_dir, swe_parts(), set()
        self.buffers = {(p, k): [] for p in SWE_PARTS for k in ("runs", "steps")}
        self.chars = dict.fromkeys(self.buffers, 0)
        self.writers = {
            (p, k): pq.ParquetWriter(self._partial(p, k), RUN_SCHEMA if k == "runs" else STEP_SCHEMA,
                                     compression="zstd")
            for p, k in self.buffers
        }

    def _partial(self, part: str, kind: str) -> Path:
        path = swe_file(part, kind, self.out_dir)
        return path.with_name(path.name + ".part")

    def add(self, run: dict, steps: list[dict]) -> str:
        validate(run, steps)
        if run["run_id"] in self.seen:
            raise ValueError(f"duplicate run_id {run['run_id']}")
        self.seen.add(run["run_id"])
        part = self.parts[run["task_group"]]
        for kind, records in (("runs", [run]), ("steps", steps)):
            key = part, kind
            self.buffers[key] += records
            self.chars[key] += sum(len(r["notes" if kind == "runs" else "content"]) for r in records)
            if self.chars[key] > self.BUFFER_CHARS:
                self._flush(key)
        return part

    def _flush(self, key: tuple[str, str]) -> None:
        if self.buffers[key]:
            writer = self.writers[key]
            writer.write_table(pa.Table.from_pylist(self.buffers[key], schema=writer.schema))
        self.buffers[key], self.chars[key] = [], 0

    def close(self) -> None:
        """Flush, then give the finished files their final names."""
        for key, writer in self.writers.items():
            self._flush(key)
            writer.close()
        for part, kind in self.writers:
            self._partial(part, kind).replace(swe_file(part, kind, self.out_dir))


def load_swe_runs(part: str, *, confirmatory: bool = False, purpose: str = "", columns: list[str] | None = None,
                  out_dir: Path = PROCESSED_DIR) -> list[dict]:
    """Run records of one part (labels included). The test part is guarded and logged."""
    if part not in SWE_PARTS:
        raise ValueError(f"unknown part {part!r}")
    _guard("the SWE-rebench OpenHands runs", part, confirmatory, purpose)
    return pq.read_table(swe_file(part, "runs", out_dir), columns=columns, use_threads=False).to_pylist()


def iter_swe_steps(part: str, first: int | None = None, *, confirmatory: bool = False, purpose: str = "",
                   columns: list[str] | None = None, out_dir: Path = PROCESSED_DIR) -> Iterator[dict]:
    """Step records of one part in run order; ``first=k`` keeps only the first k steps of a run.

    Streams, because the steps of a part do not fit in memory comfortably.
    """
    if part not in SWE_PARTS:
        raise ValueError(f"unknown part {part!r}")
    _guard("the SWE-rebench OpenHands steps", part, confirmatory, purpose)
    return _swe_steps(swe_file(part, "steps", out_dir), first, columns)


def _swe_steps(path: Path, first: int | None, columns: list[str] | None) -> Iterator[dict]:
    wanted = None if columns is None else list(dict.fromkeys([*columns, "step_index"]))
    source = pq.ParquetFile(path, pre_buffer=False, buffer_size=1 << 20)
    for batch in source.iter_batches(batch_size=1024, columns=wanted, use_threads=False):
        if first is not None:
            batch = batch.filter(pc.less(batch["step_index"], first))
        yield from batch.to_pylist()


# --- BFCL multi-turn --------------------------------------------------------------------------

BFCL_VARIANTS = ("base", "miss_func", "miss_param", "long_context")
BFCL_DATA = "berkeley-function-call-leaderboard/bfcl_eval/data"


def bfcl_records(variant: str, answers: bool = False, raw_dir: Path = RAW_DIR) -> list[dict]:
    """Conversations of one variant, or its reference calls."""
    folder = raw_dir / "bfcl_multi_turn" / BFCL_DATA / ("possible_answer" if answers else "")
    text = (folder / f"BFCL_v4_multi_turn_{variant}.json").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def bfcl_cluster(conversation_id: str) -> str:
    """The base conversation: the number at the end of ``id``, padded to three digits."""
    return f"{int(conversation_id.rsplit('_', 1)[1]):03d}"
