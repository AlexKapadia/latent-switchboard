"""WorkBench scoring, tools and the template split. No model is needed."""

import json
import random

import pytest

from testbed import workbench as wb

pytestmark = pytest.mark.skipif(not wb.available(), reason="WorkBench files are not downloaded")


@pytest.fixture(scope="module")
def tasks():
    return wb.load_tasks()


def test_benchmark_shape(tasks):
    assert len(tasks) == 690
    groups = [t.task_group for t in tasks]
    assert len(set(groups)) == 69 and all(groups.count(g) == 10 for g in set(groups))
    assert sum(len(t.domains) > 1 for t in tasks) == 210
    assert all(set(wb.action_domains(t)) <= set(t.domains) for t in tasks)


def test_scorer_on_all_tasks(tasks):
    """Replay succeeds everywhere. Doing nothing succeeds on the 122 tasks with empty ground truth
    and on two more whose only ground-truth action writes the value already stored."""
    replay = [wb.score(list(t.outcome), t)["success"] for t in tasks]
    nothing = {t.task_id for t in tasks if wb.score([], t)["success"]}
    empty = {t.task_id for t in tasks if not t.needs_action}
    assert all(replay)
    assert len(empty) == 122
    assert nothing - empty == {"customer_relationship_manager-031", "customer_relationship_manager-032"}
    assert empty <= nothing


def test_tool_calls_are_confined_and_replayable():
    wb.reset()
    name, status, result, action = wb.call_tool(("email",), "company_directory__find_email_address", {"name": "aisha"})
    assert (name, status) == ("company_directory.find_email_address", "ok") and "@" in result and action
    assert wb.call_tool(("email",), "calendar__search_events", {"query": "a"})[1::2] == ("error", None)
    assert wb.call_tool(("email",), "email__send_email", {"wrong": "a"})[1::2] == ("error", None)
    assert wb.call_tool(("email",), "email__delete_email", {"email_id": "nope"})[1] == "error"
    # an error word inside returned data is not an error
    assert wb.call_tool(("email",), "email__search_emails", {"query": ""})[1] == "ok"
    wb.reset()


def test_wrong_or_extra_action_fails(tasks):
    task = next(t for t in tasks if t.task_group == "analytics/00")
    extra = 'email.send_email.func(recipient="a@b.com", subject="x", body="y")'
    assert wb.score([*task.outcome, extra], task) == {"success": False, "side_effects": True}


def test_split_file_matches_procedure():
    from testbed.make_splits import PATH, SEED, build, load_split

    stored = json.loads(PATH.read_text())
    split = load_split()
    assert stored["seed"] == SEED == 20261227 and stored["workbench_commit"] == wb.COMMIT
    assert split == build()
    assert stored["template_sha256"] == dict(sorted(wb.template_hashes().items()))
    sides = {s: {g for g, v in split.items() if v == s} for s in ("train", "validation", "test")}
    assert [len(sides[s]) for s in ("train", "validation", "test")] == [27, 7, 35]
    assert set(split) == {t.task_group for t in wb.load_tasks()}
    # independent re-derivation of the shuffle for the multi-domain stratum
    order = sorted(split)
    random.Random(20261227).shuffle(order)
    multi = [g for g in order if g.startswith("multi_domain/")]
    assert [split[g] for g in multi] == ["train"] * 8 + ["validation"] * 2 + ["test"] * 11
