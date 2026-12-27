"""The whole loop driven by a scripted fake model: no LLM, no server."""

import copy
import json

import pytest

from eventjepa.router import FINISH, LLMSupervisorRouter, SequenceRouter, UniformRouter
from testbed import prompts
from testbed import workbench as wb
from testbed.llm import LLMError, ModelSpec, Reply
from testbed.schema import validate_run
from testbed.system import CANDIDATES, CONDITIONS, Limits, SharedState, System, Turn, oracle_order

pytestmark = pytest.mark.skipif(not wb.available(), reason="WorkBench files are not downloaded")

WORKER = ModelSpec("fake-worker", 1000, 100)
ROUTERS = {c: ModelSpec(f"fake-{c}", 1000, 10) for c in CONDITIONS if c.startswith("llm_")}


class FakeLLM:
    """Workers make one directory lookup, then report. The router model replays `route`."""

    def __init__(self, route=(), router_reply=None):
        self.route = list(route)
        self.router_reply = router_reply
        self.worker_requests = []
        self.router_requests = 0

    def chat(self, spec, messages, tools=None, schema=None):
        if schema is not None:
            assert tools is None and spec.tag != WORKER.tag
            self.router_requests += 1
            if isinstance(self.router_reply, Exception):
                raise self.router_reply
            text = self.router_reply or json.dumps({"next": self.route.pop(0) if self.route else FINISH})
            return Reply(text, [], 50, 5, {"model": spec.tag})
        self.worker_requests.append(copy.deepcopy((spec, messages, tools)))
        if messages[-1]["role"] == "user":
            calls = [{"name": "company_directory__find_email_address", "arguments": {"name": n}} for n in ("aisha", "zz")]
            return Reply("", calls, 100, 10, {"model": spec.tag})
        return Reply("done", [], 120, 7, {"model": spec.tag})


@pytest.fixture(scope="module")
def tasks():
    from testbed.make_splits import load_split

    split = load_split()
    return [t for t in wb.load_tasks() if split[t.task_group] == "train"]


@pytest.fixture(scope="module")
def multi(tasks):
    return next(t for t in tasks if len(t.domains) > 1 and t.needs_action)


def run(condition, task, llm=None, repeat=0, limits=Limits()):
    llm = llm or FakeLLM(["email"])
    system = System(llm, WORKER, limits, ROUTERS)
    return (*system.run(task, condition, f"{condition}-x", repeat, 0, "test"), llm)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_logs_validate_and_totals_add_up(condition, multi):
    steps, record, detail, _ = run(condition, multi)
    validate_run(steps, record)
    json.dumps([steps, record, detail])
    assert record["router"] == condition and all(s["chosen_by"] == condition for s in steps)
    routing = [s for s in steps if s["is_routing_step"]]
    assert [s["selected"] for s in routing] == [s["content"] for s in routing] == detail["route"]
    assert record["routing_seconds"] == pytest.approx(sum(s["t_end"] - s["t_start"] for s in routing))
    assert 0 <= record["routing_seconds"] <= record["wall_seconds"]
    assert steps[-1]["t_end"] <= record["wall_seconds"]
    if condition.startswith("llm_"):
        assert record["routing_tokens"] == 55 * len(routing) == 110
        assert record["router_model"] == f"fake-{condition}"
    else:
        assert record["routing_tokens"] == 0 and record["router_model"] is None
    # each fake worker turn costs 110 + 127 tokens; parallel calls are not double counted
    turns = 1 if condition == "single_agent" else len(detail["route"]) - (detail["stopped"] == "finish")
    assert record["tokens_total"] - record["routing_tokens"] == 237 * turns
    assert bool(routing) == (condition != "single_agent")


def test_router_swap_changes_only_routing(multi):
    """Two routers that make the same choices give byte-identical worker requests and steps."""
    order = list(oracle_order(multi))
    logs = {}
    for condition in ("oracle_domains", "llm_supervisor", "llm_supervisor_small", "llm_supervisor_large"):
        steps, record, detail, llm = run(condition, multi, FakeLLM([*order, FINISH]))
        assert detail["route"] == [*order, FINISH]
        work = [{k: v for k, v in s.items() if k not in ("run_id", "chosen_by", "t_start", "t_end")}
                for s in steps if not s["is_routing_step"]]
        logs[condition] = (llm.worker_requests, work, detail["actions"], record["success"])
    first = logs["oracle_domains"]
    assert all(other == first for other in logs.values())


def test_worker_prompts_and_tools_identical_across_conditions(tasks, multi):
    """Hash what the model actually receives, per specialist, under every team condition."""
    reference = prompts.worker_hashes()
    seen = {}
    for condition in (c for c in CONDITIONS if c != "single_agent"):
        llm = FakeLLM(["analytics", "calendar", "customer_relationship_manager", "project_management", "email"])
        run(condition, multi, llm)
        for spec, messages, tools in llm.worker_requests:
            assert spec == WORKER
            name = next(d for d in wb.DOMAINS if messages[0]["content"] == prompts.specialist_system(d))
            assert json.dumps(tools, sort_keys=True) == json.dumps(wb.tool_schemas((name,)), sort_keys=True)
            assert messages[1]["content"].startswith(f"User request:\n{multi.text}\n\nWork done so far:\n")
            seen.setdefault(condition, set()).add(name)
        assert prompts.worker_hashes() == reference
    assert all(seen[c] == set(wb.DOMAINS) for c in ("round_robin", "llm_supervisor"))
    assert not any(c in json.dumps(reference) or c in prompts.specialist_system("email") for c in CONDITIONS)


def test_specialists_see_only_their_tools():
    for d in wb.DOMAINS:
        names = {s["function"]["name"].split("__")[0] for s in wb.tool_schemas((d,))}
        assert names == {d, "company_directory"}


def test_step_cap_holds(multi):
    steps, _, detail, llm = run("llm_supervisor", multi, FakeLLM(["email"] * 50), limits=Limits(max_turns=3))
    assert detail["route"] == ["email"] * 3 and detail["stopped"] == "step_cap"
    assert llm.router_requests == 3 and not any(s["action_type"] == "finish" for s in steps)


def test_tool_iteration_cap_holds(multi):
    class Loops(FakeLLM):
        def chat(self, spec, messages, tools=None, schema=None):
            if schema is None:
                messages = messages[:2]
            return super().chat(spec, messages, tools, schema)

    llm = Loops(["email"])
    _, _, detail, _ = run("llm_supervisor", multi, llm, limits=Limits(max_calls_per_turn=4))
    assert len(llm.worker_requests) == 4 and detail["route"] == ["email", FINISH]


def test_finish_rules(tasks, multi):
    _, record, detail, _ = run("llm_supervisor", multi, FakeLLM([FINISH]))
    assert detail["route"] == [FINISH] and record["n_steps"] == 1 and record["success"] is False
    idle = next(t for t in tasks if not t.needs_action)
    _, record, detail, _ = run("oracle_domains", idle)
    assert detail["route"] == [FINISH] and record["success"] is True


def test_oracle_routes_exactly_the_needed_domains(tasks):
    for task in tasks:
        router = SequenceRouter("oracle_domains", oracle_order(task))
        state, route = SharedState(task.text), []
        while (choice := router.route(state, CANDIDATES).chosen) != FINISH:
            route.append(choice)
            state.turns.append(Turn(choice))
        assert route == ([d for d in wb.DOMAINS if d in task.domains] if task.needs_action else [])
        assert set(wb.action_domains(task)) <= set(route)


def test_round_robin_order_is_fixed(tasks):
    for task in tasks[:3]:
        assert run("round_robin", task)[2]["route"] == [*wb.DOMAINS, FINISH]


def test_random_is_seeded_and_never_finishes_first(multi):
    routes = [run("random", multi, repeat=r)[2]["route"] for r in range(12)]
    assert routes == [run("random", multi, repeat=r)[2]["route"] for r in range(12)]
    assert len({tuple(r) for r in routes}) > 3
    first = {UniformRouter(i).route(SharedState(""), CANDIDATES).chosen for i in range(300)}
    assert first == set(wb.DOMAINS)
    later = [UniformRouter(i).route(SharedState("", [Turn("email")]), CANDIDATES).chosen for i in range(3000)]
    assert all(abs(later.count(c) / 3000 - 1 / 6) < 0.04 for c in CANDIDATES)


@pytest.mark.parametrize("bad", ["not json", '{"next": "nobody"}', "[]", '{"other": 1}'])
def test_unusable_router_answer_is_a_marked_fallback(bad):
    router = LLMSupervisorRouter("llm_supervisor", lambda m, s: Reply(bad, [], 5, 1), prompts.supervisor_messages)
    first = router.route(SharedState("t"), CANDIDATES)
    later = router.route(SharedState("t", [Turn("email")]), CANDIDATES)
    assert (first.chosen, first.fallback, later.chosen, later.fallback) == ("analytics", True, FINISH, True)


def test_server_errors_fail_the_run_but_are_logged(multi):
    steps, record, detail, _ = run("llm_supervisor", multi, FakeLLM(router_reply=LLMError("HTTP 400")))
    validate_run(steps, record)
    assert record["success"] is False and detail["errors"] and detail["route"] == [FINISH]


def test_supervisor_does_not_see_the_answer(multi):
    text = json.dumps(prompts.supervisor_messages(SharedState(multi.text), CANDIDATES))
    assert "oracle" not in text and not any(a in text for a in multi.outcome)
