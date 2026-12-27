"""The supervisor-and-specialists system: a two-node LangGraph loop around a swappable router.

router node -> specialist node -> router node -> ... until FINISH or the step cap. Both nodes are
plain functions that time and log themselves, so no timing depends on LangGraph internals.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from eventjepa.router import FINISH, Decision, LLMSupervisorRouter, Router, SequenceRouter, UniformRouter
from testbed import prompts, workbench
from testbed.llm import LLMError, ModelSpec
from testbed.workbench import DOMAINS, Task

SYSTEM = "workbench/ours-langgraph"
CONDITIONS = ("llm_supervisor", "llm_supervisor_small", "llm_supervisor_large", "random", "round_robin",
              "oracle_domains", "single_agent")
CANDIDATES = (*DOMAINS, FINISH)
CONTENT_LIMIT = 4000
NOTES = (
    f"content is cut at {CONTENT_LIMIT} characters. A model response with several tool calls gives one "
    "step per call: the first carries the response's time and tokens, the others only their own tool "
    "time and 0 tokens. tokens_in counts the whole prompt including cached tokens."
)


@dataclass(frozen=True)
class Limits:
    max_turns: int = 6
    max_calls_per_turn: int = 8
    max_calls_single: int = 20


@dataclass
class Turn:
    agent: str
    calls: list[dict[str, Any]] = field(default_factory=list)  # name, arguments, status
    message: str = ""


@dataclass
class SharedState:
    """What routers and specialists may see."""

    text: str
    turns: list[Turn] = field(default_factory=list)


@dataclass
class RunContext:
    state: SharedState
    router: Router | None
    router_name: str
    t0: float
    steps: list[dict[str, Any]] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    llm: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stopped: str = ""

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def log(self, **values: Any) -> None:
        values["content"] = values["content"][:CONTENT_LIMIT]
        self.steps.append({"step_index": len(self.steps), "chosen_by": self.router_name, "tool_name": None,
                           "router_scores": None, "fallback": None, "status": None, "step_label": None,
                           "selected": None, **values})


class _GraphState(TypedDict):
    ctx: RunContext
    next: str


def oracle_order(task: Task) -> tuple[str, ...]:
    """Specialists the task needs: its declared domains, or none when no action is required."""
    return task.domains if task.needs_action else ()


class System:
    """Everything except the router is fixed here and identical in every condition."""

    def __init__(self, llm: Any, worker: ModelSpec, limits: Limits = Limits(),
                 router_models: dict[str, ModelSpec] | None = None):
        self.llm = llm
        self.worker = worker
        self.limits = limits
        self.router_models = router_models or {}
        self.schemas = {d: workbench.tool_schemas((d,)) for d in DOMAINS}
        self.all_schemas = workbench.tool_schemas(DOMAINS)
        self.graph = self._build()

    # -- routers -------------------------------------------------------------------------------

    def make_router(self, condition: str, task: Task, run_seed: str) -> Router | None:
        if condition == "single_agent":
            return None
        if condition == "random":
            return UniformRouter(run_seed)
        if condition == "round_robin":
            return SequenceRouter("round_robin", DOMAINS)
        if condition == "oracle_domains":
            return SequenceRouter("oracle_domains", oracle_order(task))
        spec = self.router_models[condition]
        return LLMSupervisorRouter(
            condition, lambda messages, schema: self.llm.chat(spec, messages, schema=schema),
            prompts.supervisor_messages)

    # -- graph ---------------------------------------------------------------------------------

    def _build(self) -> Any:
        graph = StateGraph(_GraphState)
        graph.add_node("router", self._route)
        graph.add_node("specialist", self._specialist)
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", lambda s: "end" if s["next"] == FINISH else "work",
                                    {"end": END, "work": "specialist"})
        graph.add_conditional_edges("specialist", self._after_turn, {"end": END, "route": "router"})
        return graph.compile()

    def _route(self, state: _GraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        start = ctx.now()
        try:
            decision = ctx.router.route(ctx.state, CANDIDATES)
        except LLMError as exc:  # the router's prompt failed: finish, and say so
            ctx.errors.append(f"router: {exc}")
            decision = Decision(FINISH, CANDIDATES, ctx.router_name, fallback=True)
        ctx.decisions.append(decision)
        if decision.info:
            ctx.llm.append({"role": "router", "tokens_in": decision.tokens_in, "tokens_out": decision.tokens_out,
                            **decision.info})
        ctx.log(agent="router", candidates=list(CANDIDATES), router_scores=decision.scores or None,
                fallback=decision.fallback, action_type="finish" if decision.chosen == FINISH else "route",
                content=decision.chosen, selected=decision.chosen, t_start=start, t_end=ctx.now(),
                tokens_in=decision.tokens_in, tokens_out=decision.tokens_out, is_routing_step=True)
        if decision.chosen == FINISH:
            ctx.stopped = "finish"
        return {"next": decision.chosen}

    def _after_turn(self, state: _GraphState) -> str:
        ctx = state["ctx"]
        if len(ctx.state.turns) >= self.limits.max_turns:
            ctx.stopped = "step_cap"
            return "end"
        return "route"

    def _specialist(self, state: _GraphState) -> dict[str, Any]:
        ctx, name = state["ctx"], state["next"]
        self._act(ctx, name, (name,), self.schemas[name], prompts.specialist_messages(name, ctx.state),
                  self.limits.max_calls_per_turn, CANDIDATES)
        return {}

    # -- agent ---------------------------------------------------------------------------------

    def _act(self, ctx: RunContext, name: str, domains: tuple[str, ...], schemas: list[dict[str, Any]],
             messages: list[dict[str, Any]], max_calls: int, candidates: Sequence[str]) -> None:
        """One turn: tool calls until the agent answers in text or uses up its model calls."""
        turn = Turn(name)
        base = {"agent": name, "candidates": list(candidates), "is_routing_step": False}
        for _ in range(max_calls):
            start = ctx.now()
            try:
                reply = self.llm.chat(self.worker, messages, tools=schemas)
            except LLMError as exc:
                ctx.errors.append(f"{name}: {exc}")
                turn.message = "(stopped: the model's output could not be used)"
                ctx.log(**base, action_type="message", content=f"ERROR {exc}", status="error",
                        t_start=start, t_end=ctx.now(), tokens_in=None, tokens_out=None)
                break
            ctx.llm.append({"role": name, "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out, **reply.info})
            if not reply.tool_calls:
                turn.message = reply.content.strip()
                ctx.log(**base, action_type="message", content=turn.message, status="ok", t_start=start,
                        t_end=ctx.now(), tokens_in=reply.tokens_in, tokens_out=reply.tokens_out)
                break
            messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
                {"function": {"name": c["name"], "arguments": c["arguments"]}} for c in reply.tool_calls]})
            for i, call in enumerate(reply.tool_calls):
                began = start if i == 0 else ctx.now()
                tool, status, result, action = workbench.call_tool(domains, call["name"], call["arguments"])
                if action is not None:
                    ctx.actions.append(action)
                turn.calls.append({"name": tool, "arguments": call["arguments"], "status": status})
                messages.append({"role": "tool", "tool_name": call["name"], "content": result})
                ctx.log(**base, action_type="tool_call", tool_name=tool, status=status,
                        content=json.dumps({"arguments": call["arguments"], "result": result}),
                        t_start=began, t_end=ctx.now(),
                        tokens_in=reply.tokens_in if i == 0 else 0, tokens_out=reply.tokens_out if i == 0 else 0)
        else:
            turn.message = "(stopped: limit on tool calls in one turn reached)"
        ctx.state.turns.append(turn)

    # -- one run -------------------------------------------------------------------------------

    def run(self, task: Task, condition: str, run_id: str, repeat: int, base_seed: int,
            revision: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        """Run one task. Returns (step records, run record, detail record)."""
        workbench.reset()
        router = self.make_router(condition, task, f"{base_seed}/{task.task_id}/{repeat}")
        ctx = RunContext(SharedState(task.text), router, condition, time.perf_counter())
        if router is None:
            self._act(ctx, "single_agent", DOMAINS, self.all_schemas, prompts.single_messages(ctx.state),
                      self.limits.max_calls_single, ())
            ctx.stopped = "finish"
        else:
            self.graph.invoke({"ctx": ctx, "next": ""}, {"recursion_limit": 2 * self.limits.max_turns + 5})
        wall = ctx.now()
        workbench.reset()

        verdict = workbench.score(ctx.actions, task)
        head = {"run_id": run_id, "task_id": task.task_id, "task_group": task.task_group, "system": SYSTEM}
        steps = [{**head, **s} for s in ctx.steps]
        routing = [s for s in ctx.steps if s["is_routing_step"]]
        router_spec = self.router_models.get(condition)
        run = {
            **head,
            # As in WorkBench, a run whose agent hit a server or context error does not count.
            "success": verdict["success"] and not ctx.errors,
            "failure_origin": None, "seed": base_seed, "router": condition,
            "worker_model": self.worker.tag, "router_model": router_spec.tag if router_spec else None,
            "wall_seconds": wall,
            "routing_seconds": sum(s["t_end"] - s["t_start"] for s in routing),
            "tokens_total": sum((s["tokens_in"] or 0) + (s["tokens_out"] or 0) for s in ctx.steps),
            "routing_tokens": sum(s["tokens_in"] + s["tokens_out"] for s in routing),
            "n_steps": len(steps), "source_revision": revision, "notes": NOTES,
        }
        detail = {
            "run_id": run_id, "repeat": repeat, "stopped": ctx.stopped, "errors": ctx.errors,
            "route": [d.chosen for d in ctx.decisions], "fallbacks": sum(bool(d.fallback) for d in ctx.decisions),
            "oracle": list(oracle_order(task)), "declared_domains": list(task.domains),
            "needs_action": task.needs_action, "state_correct": verdict["success"],
            "side_effects": verdict["side_effects"], "actions": ctx.actions, "llm": ctx.llm,
        }
        return steps, run, detail
