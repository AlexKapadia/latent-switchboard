"""Every prompt in the testbed. Worker prompts never mention the router or the condition."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from testbed.workbench import DOMAINS, tool_schemas

# Date sentence as in WorkBench's own runner (src/evals/inference.py).
DATETIME = (
    "Today's date is Thursday, 2023-11-30 and the current time is 00:00:00. "
    "Remember the current date and time when completing tasks. "
    "Meetings must not start before 9am or end after 6pm."
)

DESCRIPTIONS = {
    "analytics": "website analytics: visits, engaged users, session duration, traffic sources, plots",
    "calendar": "calendar: search, create, update and delete events and meetings",
    "customer_relationship_manager": "customer records (CRM): search, add, update, reassign and delete customers",
    "project_management": "project board: search, create, update, move, reassign and delete tasks",
    "email": "email: search, send, reply to, forward and delete emails",
}

ACT = (
    "Do not ask for confirmation: carry out actions immediately with the tools. Only do what the "
    "request asks for. If the request has a condition, check it first, and if it is not met do not "
    "act. Search results show at most 5 records for emails, events and customers, so narrow the "
    "search or repeat it if more may match. If you need a person's email address, look it up in "
    "the company directory."
)

SPECIALIST_SYSTEM = (
    "{datetime}\n\nYou are the {name} specialist in a team that handles one user request. Your "
    "tools cover {description}. The other specialists cover: {others}.\n\n"
    "Do only the part of the request that your tools cover, using the results your teammates "
    "reported. If part of the request depends on information only a teammate can find and it has "
    "not been reported yet, do not guess and do not act on it. Your teammates act through their own "
    "turns: never try to call a tool that is not in your list. If nothing in the request is left "
    "for you, call no tools and say so. {act}\n\n"
    "When you are done, write a short final message for your teammates: what you did, and every "
    "fact they need for the rest of the request (names, email addresses, dates, numbers, and "
    "whether a condition holds)."
)

SPECIALIST_USER = "User request:\n{task}\n\nWork done so far:\n{history}\n\nDo your part now."

SINGLE_SYSTEM = (
    "{datetime}\n\nYou handle one user request with tools for email, calendar, website analytics, "
    "a project board, customer records and the company directory. {act}\n\n"
    "When you are done, write a short final message saying what you did."
)

SINGLE_USER = "User request:\n{task}"

SUPERVISOR_SYSTEM = (
    "{datetime}\n\nYou are the supervisor of a team that handles one user request. Decide who acts "
    "next. The specialists are:\n{team}\n\n"
    "Each specialist can use only its own tools and sees the work done so far. A specialist whose "
    "information is needed by another one must act first. Choose FINISH when the request has been "
    "fully handled, or when a condition in the request is not met and nothing is left to do."
)

SUPERVISOR_USER = (
    "User request:\n{task}\n\nWork done so far:\n{history}\n\n"
    'Who acts next? Answer with JSON: {{"next": "<name>"}} where <name> is one of: {options}.'
)


def render_history(turns: Sequence[Any]) -> str:
    if not turns:
        return "(nothing yet)"
    blocks = []
    for i, turn in enumerate(turns, 1):
        lines = [f"[{i}] {turn.agent}"]
        lines += [f"- {c['name']}({json.dumps(c['arguments'], sort_keys=True)}) -> {c['status']}" for c in turn.calls]
        lines.append(f"Message: {turn.message or '(no message)'}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def specialist_system(name: str) -> str:
    others = "; ".join(f"{d} ({DESCRIPTIONS[d]})" for d in DOMAINS if d != name)
    return SPECIALIST_SYSTEM.format(
        datetime=DATETIME, name=name, description=DESCRIPTIONS[name], others=others, act=ACT)


def specialist_messages(name: str, state: Any) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": specialist_system(name)},
        {"role": "user", "content": SPECIALIST_USER.format(task=state.text, history=render_history(state.turns))},
    ]


def single_messages(state: Any) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SINGLE_SYSTEM.format(datetime=DATETIME, act=ACT)},
        {"role": "user", "content": SINGLE_USER.format(task=state.text)},
    ]


def supervisor_messages(state: Any, candidates: Sequence[str]) -> list[dict[str, Any]]:
    team = "\n".join(f"- {d}: {DESCRIPTIONS[d]}" for d in candidates if d in DESCRIPTIONS)
    return [
        {"role": "system", "content": SUPERVISOR_SYSTEM.format(datetime=DATETIME, team=team)},
        {"role": "user", "content": SUPERVISOR_USER.format(
            task=state.text, history=render_history(state.turns), options=", ".join(candidates))},
    ]


def worker_hashes() -> dict[str, str]:
    """SHA-256 of each worker-facing prompt template and tool schema."""
    parts: dict[str, str] = {"specialist_user": SPECIALIST_USER}
    for d in DOMAINS:
        parts[f"system/{d}"] = specialist_system(d)
        parts[f"tools/{d}"] = json.dumps(tool_schemas((d,)), sort_keys=True)
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in parts.items()}
