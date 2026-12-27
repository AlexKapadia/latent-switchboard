"""Scheduler and statistics on small hand-made inputs."""

from collections import Counter

import pandas as pd
import pytest

from eventjepa.router import FINISH
from testbed import analysis as an
from testbed import workbench as wb
from testbed.llm import Ollama


def test_schedule_is_balanced_and_interleaved():
    from testbed.runner import schedule

    arms = [("a", 0), ("a", 1), ("b", 0), ("c", 0)]
    tasks = list(range(10))
    plan = schedule(tasks, arms, 1)
    assert plan == schedule(tasks, arms, 1)
    assert Counter(plan) == Counter((t, c, r) for t in tasks for c, r in arms)
    for p in range(4):  # inside a pass, neighbours never share an arm and arms are balanced
        block = [(c, r) for _, c, r in plan[p * 10 : (p + 1) * 10]]
        assert all(x != y for x, y in zip(block, block[1:])) and max(Counter(block).values()) <= 3


@pytest.mark.skipif(not wb.available(), reason="WorkBench files are not downloaded")
def test_samples_are_train_only_stratified_and_disjoint():
    from testbed.make_splits import load_split
    from testbed.runner import sample_tasks

    split = load_split()
    first, second = sample_tasks(27, 5), sample_tasks(54, 5, 27)
    assert {split[t.task_group] for t in first + second} == {"train"}
    assert set(Counter(t.task_group for t in first).values()) == {1}
    assert set(Counter(t.task_group for t in second).values()) == {2}
    assert not {t.task_id for t in first} & {t.task_id for t in second}
    assert len(sample_tasks(270, 5)) == 270
    with pytest.raises(ValueError):
        sample_tasks(271, 5)


def test_step_accuracy():
    f = an._step_accuracy
    assert f(["a", "b", FINISH], ["a", "b"]) == (3, 3)
    assert f(["a", FINISH], ["a", "b"]) == (1, 2)  # stopped too early
    assert f(["a", "a", "b", FINISH], ["a", "b"]) == (3, 4)  # a repeat is wrong
    assert f([FINISH], []) == (1, 1)
    assert f(["a", FINISH], []) == (1, 2)


def test_carry_in_counts_only_first_call_per_role():
    call = {"tokens_in": 100, "prefill_s": 1.0}
    calls = [{**call, "role": "x", "cached_tokens": 50}, {**call, "role": "x", "cached_tokens": 90},
             {**call, "role": "y", "cached_tokens": 0}]
    tokens, seconds = an._carry_in(calls)
    assert tokens == 50 and seconds == pytest.approx(50 * 3 / 160)


def test_cluster_bootstrap_uses_templates():
    # ten identical tasks per template: the interval must be as wide as for the templates alone
    df = pd.DataFrame({"task_group": [f"t{i}" for i in range(10) for _ in range(10)],
                       "x": [float(i % 2) for i in range(10) for _ in range(10)]})
    mean, low, high = an.mean_ci(df, "x")
    assert mean == 0.5 and low <= 0.2 and high >= 0.8
    assert an.ratio_ci(df.assign(y=2.0), "x", "y")[0] == 0.25


def test_client_refuses_remote_hosts():
    with pytest.raises(ValueError):
        Ollama("https://ollama.com")
