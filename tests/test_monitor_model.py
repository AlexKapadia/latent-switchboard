"""Scores, baselines and the within-task statistic of the H5 monitoring study."""

import numpy as np
import pytest
import torch

from eventjepa import monitor as m
from eventjepa import stats

DIM = 16
TRAINING = {"heads": 4, "max_steps": 8, "predictor_hidden": 32, "batch_size": 32, "weight_decay": 1e-4, "epochs": 25,
            "patience": 25, "stop_on": "prediction", "collapse_threshold": 0.05}
MODEL = {"width": 16, "depth": 2, "dropout": 0.0, "lr": 1e-3, "tau": 0.99, "weights": [25, 25, 1]}
SCHEMA = m.Schema(("observer", "item_manager", "clue_solver", "planner"), ("tool_call", "message"))
AGENT_CYCLE = ("observer", "clue_solver", "item_manager")


def synthetic(n_tasks, seed, always_successful=False):
    """Topic t+1 follows topic t by +1 in successful runs and by a random jump in failed ones.
    Each step alone has the same distribution in both groups from the second step on."""
    rng = np.random.default_rng(seed)
    topics = np.random.default_rng(99).normal(size=(6, DIM))
    vectors, runs, failed, tasks = {}, [], [], []
    for task in range(n_tasks):
        for repeat in range(4):
            fail = repeat % 2 == 1 and not always_successful
            topic, steps = int(rng.integers(6)), []
            for t in range(5):
                text = f"{task}-{repeat}-{t}-{seed}"
                v = topics[topic] + 0.1 * rng.normal(size=DIM)
                vectors[m.content_key(text)] = v / np.linalg.norm(v)
                steps.append({"agent": AGENT_CYCLE[t % 3], "action_type": "message", "content": text})
                topic = (topic + (int(rng.integers(2, 6)) if fail else 1)) % 6
            runs.append(steps)
            failed.append(fail)
            tasks.append(task)
    return m.build_features(runs, vectors, SCHEMA), np.array(failed), np.array(tasks), runs, vectors


@pytest.fixture(scope="module")
def fitted():
    torch.set_num_threads(4)
    train, *_ = synthetic(100, 1, always_successful=True)
    held, *_ = synthetic(20, 2, always_successful=True)
    return m.fit_monitor("jepa", train, held, MODEL, TRAINING, seed=0)


def test_statistic_on_known_scores():
    failed = np.array([1, 0, 0, 1, 1, 0, 0, 0])
    tasks = np.array(list("aaabbbcc"))
    assert m.within_task_auroc(failed.astype(float), failed, tasks) == 1.0
    assert m.within_task_auroc(-failed.astype(float), failed, tasks) == 0.0
    assert m.within_task_auroc(np.zeros(8), failed, tasks) == 0.5
    table = m.pair_table(np.zeros(8), failed, tasks)
    assert table.tasks == ["a", "b"] and table.pairs.tolist() == [2, 2]  # c has one outcome only
    scores = np.random.default_rng(0).normal(size=8)
    assert m.within_task_auroc(scores, failed, tasks) == m.within_task_auroc(np.exp(3 * scores) + 1, failed, tasks)


def test_statistic_agrees_with_the_statistics_module():
    rng = np.random.default_rng(1)
    tasks = np.repeat(np.arange(60), 3).astype(str)
    failed = rng.random(180) < 0.5
    scores = np.round(rng.normal(size=180) + failed, 1)  # rounded, so that ties occur
    ours, reference = m.pair_table(scores, failed, tasks), stats.within_task_auroc(scores, failed, tasks, n=2000)
    assert (len(ours.tasks), ours.pairs.sum()) == (reference.n_tasks, reference.n_pairs)
    assert ours.auroc == pytest.approx(reference.pooled.estimate)
    np.testing.assert_allclose(m.bootstrap(ours, 2000, 0), (reference.pooled.low, reference.pooled.high), atol=0.02)


def test_missing_score_counts_as_a_tie():
    assert m.within_task_auroc([np.nan, 1.0, 2.0], [1, 0, 0], ["a"] * 3) == 0.5


def test_bootstrap_resamples_tasks_and_pairs_the_difference():
    rng = np.random.default_rng(0)
    failed, tasks = np.tile([0, 1], 100), np.repeat(np.arange(100), 2)
    table = m.pair_table(rng.normal(size=200) + failed, failed, tasks)
    low, high = m.bootstrap(table, 2000, 0)
    assert low < table.auroc < high
    assert m.bootstrap(table, 200, 0, minus=table) == (0.0, 0.0)


def test_score_uses_only_the_first_k_steps(fitted):
    monitor, _ = fitted
    _, _, _, runs, vectors = synthetic(5, 3)
    before = monitor.errors(m.build_features(runs, vectors, SCHEMA))
    other = next(iter(vectors))
    vectors = vectors | {m.content_key("later"): vectors[other]}
    later = {"agent": "planner", "action_type": "tool_call", "content": "later"}
    for k in (2, 3, 4):
        changed = [steps[:k] + [later] * extra for extra, steps in enumerate(runs)]
        after = monitor.errors(m.build_features(changed, vectors, SCHEMA))
        np.testing.assert_allclose(m.prefix_mean(after, k), m.prefix_mean(before, k), rtol=1e-5)
    with pytest.raises(ValueError):
        m.prefix_mean(before, 5)


def test_baselines_use_only_the_first_k_steps():
    train, _, _, runs, vectors = synthetic(20, 4)
    full, cut = m.build_features(runs, vectors, SCHEMA), m.build_features([r[:3] for r in runs], vectors, SCHEMA)
    np.testing.assert_allclose(m.markov_surprise(train, full, 3), m.markov_surprise(train, cut, 3))
    np.testing.assert_allclose(m.mahalanobis(train, full, 3), m.mahalanobis(train, cut, 3), rtol=1e-5)
    assert (m.text_length(runs, 3) == m.text_length([r[:3] for r in runs], 3)).all()


def test_short_runs_have_no_error_score(fitted):
    monitor, _ = fitted
    _, _, _, runs, vectors = synthetic(1, 5)
    errors = monitor.errors(m.build_features([runs[0][:1], runs[1][:2]], vectors, SCHEMA))
    assert np.isnan(errors[0]).all() and np.isnan(errors[1]).tolist() == [False, True, True]
    assert m.prefix_mean(errors, 4)[1] == errors[1, 0]


def test_jepa_detects_a_different_transition_pattern(fitted):
    monitor, history = fitted
    features, failed, tasks, _, _ = synthetic(60, 6)
    scores = m.prefix_mean(monitor.errors(features), 4)
    assert not any(h["collapsed"] for h in history)
    assert m.within_task_auroc(scores, failed, tasks) > 0.8
    rng = np.random.default_rng(0)
    shuffled = [m.within_task_auroc(scores, rng.permutation(failed), tasks) for _ in range(50)]
    assert abs(np.mean(shuffled) - 0.5) < 0.03


def test_target_is_a_gradient_free_moving_average(fitted):
    monitor, _ = fitted
    assert not any(p.requires_grad for p in monitor.target.parameters())
    pairs = zip(monitor.target.parameters(), monitor.encoder.parameters(), strict=True)
    assert any(not torch.equal(a, b) for a, b in pairs)
    assert not monitor.train().target.training


def test_controls_train_differently():
    train, *_ = synthetic(20, 7, always_successful=True)
    short = TRAINING | {"epochs": 2}
    torch.manual_seed(0)
    initial = m.Monitor("jepa_frozen_predictor", 4, 2, DIM, 16, 2, 4, 0.0, 32, 8).predictor.state_dict()
    frozen, _ = m.fit_monitor("jepa_frozen_predictor", train, train, MODEL, short, seed=0)
    normal, _ = m.fit_monitor("jepa", train, train, MODEL, short, seed=0)
    shuffled, _ = m.fit_monitor("jepa_shuffled_target", train, train, MODEL, short, seed=0)
    assert all(torch.equal(v, initial[k]) for k, v in frozen.predictor.state_dict().items())
    assert any(not torch.equal(v, initial[k]) for k, v in normal.predictor.state_dict().items())
    assert not np.allclose(normal.errors(train), shuffled.errors(train), equal_nan=True)
    comparator, _ = m.fit_monitor("next_embedding", train, train, MODEL | {"weights": [1, 0, 0]}, short, seed=0)
    assert comparator.target is None and comparator.transitions(train)[1].shape[-1] == DIM


def test_scramble_permutes_every_prefix():
    features, *_ = synthetic(10, 8)
    for k in (2, 4):
        mixed = m.scramble(features, k, np.random.default_rng(0))
        assert mixed.text.shape[1] == k
        assert all(not torch.equal(a, b) for a, b in zip(mixed.text, features.text[:, :k]))
        assert torch.allclose(mixed.text.sum(1), features.text[:, :k].sum(1), atol=1e-4)


def test_search_draws_are_distinct_and_repeatable():
    space = {"a": [1, 2, 3], "b": [1, 2, 3, 4]}
    drawn = m.draw_configs(space, 5, 1)
    assert drawn == m.draw_configs(space, 5, 1) and len({m.config_hash(c) for c in drawn}) == 5
    assert len(m.draw_configs(space, 50, 1)) == 12
