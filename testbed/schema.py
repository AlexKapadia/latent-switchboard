"""Validation of records against testbed/TRACE_SCHEMA.md."""

from __future__ import annotations

from typing import Any

_num, _null = (int, float), type(None)
STEP = {
    "run_id": str, "task_id": str, "task_group": str, "system": str, "step_index": int, "agent": str,
    "candidates": list, "chosen_by": str, "router_scores": (dict, _null), "fallback": (bool, _null),
    "action_type": str, "tool_name": (str, _null), "content": str, "status": (str, _null),
    "t_start": (*_num, _null), "t_end": (*_num, _null), "tokens_in": (int, _null), "tokens_out": (int, _null),
    "is_routing_step": bool, "step_label": (str, _null),
    "selected": (str, _null),
}
RUN = {
    "run_id": str, "task_id": str, "task_group": str, "system": str, "success": (bool, _null),
    "failure_origin": (str, _null), "seed": (int, _null), "router": str, "worker_model": (str, _null),
    "router_model": (str, _null), "wall_seconds": (*_num, _null), "routing_seconds": (*_num, _null),
    "tokens_total": (int, _null), "routing_tokens": (int, _null), "n_steps": int, "source_revision": str,
    "notes": str,
}
ACTIONS = {"route", "tool_call", "message", "finish"}


def _check(record: dict[str, Any], fields: dict[str, Any]) -> None:
    if set(record) != set(fields):
        raise ValueError(f"fields differ from the schema: {sorted(set(record) ^ set(fields))}")
    for key, kind in fields.items():
        if not isinstance(record[key], kind) or (isinstance(record[key], bool) and kind is int):
            raise ValueError(f"{key} has type {type(record[key]).__name__}")


def validate_run(steps: list[dict[str, Any]], run: dict[str, Any]) -> None:
    _check(run, RUN)
    if run["n_steps"] != len(steps):
        raise ValueError("n_steps does not match the number of steps")
    previous = 0.0
    for i, step in enumerate(steps):
        _check(step, STEP)
        if step["step_index"] != i or step["run_id"] != run["run_id"]:
            raise ValueError("step_index or run_id is wrong")
        if step["action_type"] not in ACTIONS or step["status"] not in ("ok", "error", None):
            raise ValueError("unknown action_type or status")
        if (step["selected"] is not None) != step["is_routing_step"]:
            raise ValueError("selected must be set on routing steps and only there")
        if step["t_start"] < previous - 1e-9 or step["t_end"] < step["t_start"]:
            raise ValueError("timestamps are not monotonic")
        previous = step["t_end"]
