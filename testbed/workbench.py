"""Adapter around the pinned WorkBench copy: tasks, tools, state and scoring.

The benchmark code is imported from data/raw/workbench. Only its tool functions, sandbox state
and evaluator are used; its runner (which calls hosted APIs) is never imported.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from testbed.fetch_workbench import COMMIT, REPO

DOMAINS = ("analytics", "calendar", "customer_relationship_manager", "project_management", "email")
"""Fixed specialist order, shared by round_robin and oracle_domains. Email is last because it is
the usual reporting step; see testbed/README.md."""

_ALIASES = {"crm": "customer_relationship_manager"}
_FILES = ("analytics", "calendar", "customer_relationship_manager", "email", "multi_domain", "project_management")
GROUND_TRUTH = "v2 (top-level data/processed/tasks_and_outcomes, 2026 corrections)"
DIRECTORY = "company_directory"

# Every error reply of the WorkBench tools matches one of these; successful replies are JSON,
# an identifier, a file path or "... successfully.".
_ERROR_MARKS = ("not provided", "not found", "not valid", "Invalid ", "Missing ", "must be one of",
                "Please provide", "No search parameters", "No employee found")


@dataclass(frozen=True)
class Task:
    task_id: str
    task_group: str
    text: str
    outcome: tuple[str, ...]
    domains: tuple[str, ...]  # declared by the benchmark, in the fixed DOMAINS order

    @property
    def needs_action(self) -> bool:
        return bool(self.outcome)


def available() -> bool:
    return REPO.exists()


@lru_cache(maxsize=1)
def _modules() -> dict[str, Any]:
    if not available():
        raise FileNotFoundError("WorkBench is missing; run: uv run python testbed/fetch_workbench.py")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from src.tools import state

    # The benchmark uses paths relative to its own root; make them absolute.
    for name, path in list(state._CSV_PATHS.items()):
        state._CSV_PATHS[name] = str(REPO / path)
    from src.evals import actions, evaluation
    from src.tools import tool, toolkits

    return {"state": state, "actions": actions, "evaluation": evaluation, "toolkits": toolkits, "tool": tool}


@lru_cache(maxsize=1)
def load_tasks() -> tuple[Task, ...]:
    tasks: list[Task] = []
    for name in _FILES:
        path = REPO / "data" / "processed" / "tasks_and_outcomes" / f"{name}_tasks_and_outcomes.csv"
        groups: dict[str, str] = {}
        with path.open(newline="") as handle:
            for i, row in enumerate(csv.DictReader(handle)):
                group = groups.setdefault(row["base_template"], f"{name}/{len(groups):02d}")
                declared = {_ALIASES.get(d, d) for d in ast.literal_eval(row["domains"])}
                tasks.append(Task(
                    task_id=f"{name}-{i:03d}",
                    task_group=group,
                    text=row["task"],
                    outcome=tuple(ast.literal_eval(row["outcome"])),
                    domains=tuple(d for d in DOMAINS if d in declared),
                ))
    return tuple(tasks)


def template_hashes() -> dict[str, str]:
    """Template identifier -> SHA-256 of the template text, so the identifiers can be checked."""
    out: dict[str, str] = {}
    for name in _FILES:
        path = REPO / "data" / "processed" / "tasks_and_outcomes" / f"{name}_tasks_and_outcomes.csv"
        seen: dict[str, str] = {}
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["base_template"] not in seen:
                    seen[row["base_template"]] = f"{name}/{len(seen):02d}"
        out |= {gid: hashlib.sha256(text.encode()).hexdigest() for text, gid in seen.items()}
    return out


def domain_of(tool_name: str) -> str:
    return tool_name.split(".")[0]


def action_domains(task: Task) -> tuple[str, ...]:
    """Domains that the ground-truth (state-changing) actions write to."""
    touched = {domain_of(a) for a in task.outcome}
    return tuple(d for d in DOMAINS if d in touched)


def tools_for(domains: tuple[str, ...]) -> list[Any]:
    """Tools of the given domains plus the company directory, in the benchmark's own order."""
    keep = {*domains, DIRECTORY}
    return [t for t in _modules()["toolkits"].all_tools if domain_of(t.name) in keep]


def tool_schemas(domains: tuple[str, ...]) -> list[dict[str, Any]]:
    """Native tool-calling schemas exactly as WorkBench builds them, with '.' replaced by '__'."""
    schemas = []
    for t in tools_for(domains):
        schema = _modules()["tool"].tool_to_openai_schema(t)
        schema["function"]["name"] = t.name.replace(".", "__")
        schemas.append(schema)
    return schemas


def reset() -> None:
    _modules()["state"].reset_state()


def call_tool(allowed: tuple[str, ...], wire_name: str, arguments: Any) -> tuple[str, str, str, str | None]:
    """Run one tool call. Returns (tool name, status, result, replayable action or None).

    Calls that never reached a tool (unknown tool, bad argument names) have no effect on the
    databases and are not replayed at scoring.
    """
    tools = {t.name: t for t in tools_for(allowed)}
    name = wire_name.replace("__", ".")
    if name not in tools:
        known = ", ".join(n.replace(".", "__") for n in tools)
        return name, "error", f"Tool '{wire_name}' not found. Available tools: {known}", None
    if not isinstance(arguments, dict):
        return name, "error", "Tool arguments must be an object.", None
    args = {str(k): str(v) for k, v in arguments.items() if v is not None}
    try:
        result = str(tools[name](**args))
    except Exception as exc:  # bad argument names or unparsable dates; reported back to the agent
        return name, "error", f"{type(exc).__name__}: {exc}", None
    status = "error" if any(m in result[:200] for m in _ERROR_MARKS) and result[:1] not in "[{" else "ok"
    action = _modules()["actions"].convert_intermediate_step_to_function_call(name, args)
    return name, status, result, action


def score(actions: list[str], task: Task) -> dict[str, bool]:
    """WorkBench's own verdict on a list of executed calls."""
    ev = _modules()["evaluation"]
    truth = [a.replace("\n", "\\n") for a in task.outcome]
    predicted = [a.replace("\n", "\\n") for a in actions]
    correct = bool(ev.is_correct(predicted, truth, ""))
    return {"success": correct, "side_effects": bool(ev.has_side_effects(predicted, correct))}


def schema_text(schemas: list[dict[str, Any]]) -> str:
    return json.dumps(schemas, sort_keys=True)


__all__ = ["COMMIT", "DOMAINS", "Task", "load_tasks", "score", "tool_schemas", "call_tool", "reset"]
