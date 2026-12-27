"""Router interface, floor baselines and the testbed routers. The JEPA router is not here yet."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Decision:
    chosen: str
    candidates: tuple[str, ...]
    router: str
    scores: dict[str, float] = field(default_factory=dict)
    fallback: bool | None = None
    latency_s: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Router(Protocol):
    def route(self, state: Any, candidates: Sequence[str]) -> Decision: ...


def _checked(candidates: Sequence[str]) -> tuple[str, ...]:
    if not candidates:
        raise ValueError("no candidates to route to")
    return tuple(candidates)


class RandomRouter:
    """Uniform choice, ignoring the state."""

    def __init__(self, seed: int):
        self._rng = random.Random(seed)

    def route(self, state: Any, candidates: Sequence[str]) -> Decision:
        options = _checked(candidates)
        return Decision(self._rng.choice(options), options, "random")


class RoundRobinRouter:
    """Cycles through list positions, ignoring the state."""

    def __init__(self):
        self._calls = 0

    def route(self, state: Any, candidates: Sequence[str]) -> Decision:
        options = _checked(candidates)
        chosen = options[self._calls % len(options)]
        self._calls += 1
        return Decision(chosen, options, "round_robin")


# --- Routers for the multi-agent testbed -------------------------------------------------------
# One instance serves one run. `state.turns` lists the completed specialist turns, each with an
# `agent` attribute. FINISH is always the last candidate.

FINISH = "FINISH"


def _visited(state: Any) -> list[str]:
    return [turn.agent for turn in state.turns]


class UniformRouter:
    """Uniform over the candidates; FINISH only once a specialist has acted."""

    def __init__(self, seed: int | str):
        self._rng = random.Random(seed)

    def route(self, state: Any, candidates: Sequence[str]) -> Decision:
        start = time.perf_counter()
        options = _checked(candidates)
        allowed = [c for c in options if c != FINISH or state.turns]
        scores = {c: (1 / len(allowed) if c in allowed else 0.0) for c in options}
        chosen = self._rng.choice(allowed)
        return Decision(chosen, options, "random", scores, latency_s=time.perf_counter() - start)


class SequenceRouter:
    """Visits a fixed list of specialists once each, then finishes.

    With all specialists this is `round_robin`; with the specialists a task is known to need it is
    `oracle_domains`.
    """

    def __init__(self, name: str, order: Sequence[str]):
        self.name = name
        self._order = tuple(order)

    def route(self, state: Any, candidates: Sequence[str]) -> Decision:
        start = time.perf_counter()
        options = _checked(candidates)
        done = len(state.turns)
        chosen = self._order[done] if done < len(self._order) else FINISH
        if chosen not in options:
            raise ValueError(f"{chosen!r} is not a candidate")
        return Decision(chosen, options, self.name, latency_s=time.perf_counter() - start)


class LLMSupervisorRouter:
    """Asks a language model to name the next specialist or FINISH.

    `chat(messages, schema)` returns an object with `content`, `tokens_in`, `tokens_out` and
    `info`; `prompt(state, candidates)` builds the messages. The answer is constrained to the
    candidate names by a JSON schema. An unusable answer falls back to FINISH if any specialist
    has acted and to the first candidate otherwise, and is marked as a fallback.
    """

    def __init__(
        self,
        name: str,
        chat: Callable[[list[dict[str, Any]], dict[str, Any]], Any],
        prompt: Callable[[Any, Sequence[str]], list[dict[str, Any]]],
    ):
        self.name = name
        self._chat = chat
        self._prompt = prompt

    def route(self, state: Any, candidates: Sequence[str]) -> Decision:
        start = time.perf_counter()
        options = _checked(candidates)
        schema = {
            "type": "object",
            "properties": {"next": {"type": "string", "enum": list(options)}},
            "required": ["next"],
        }
        reply = self._chat(self._prompt(state, options), schema)
        try:
            chosen = json.loads(reply.content)["next"]
        except (ValueError, KeyError, TypeError):
            chosen = None
        fallback = chosen not in options
        if fallback:
            chosen = FINISH if state.turns else options[0]
        return Decision(
            chosen, options, self.name, fallback=fallback, latency_s=time.perf_counter() - start,
            tokens_in=reply.tokens_in, tokens_out=reply.tokens_out, info=dict(reply.info),
        )
