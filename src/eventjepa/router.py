"""Router interface and floor baselines. The JEPA router is deliberately not here yet."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Decision:
    chosen: str
    candidates: tuple[str, ...]
    router: str
    scores: dict[str, float] = field(default_factory=dict)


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
