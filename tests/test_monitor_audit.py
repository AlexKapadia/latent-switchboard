"""Audit of the H5 monitor for training and scoring faults (reports/dev_monitor_diagnosis.md)."""

import copy

import numpy as np
import pytest
import torch
from test_monitor_model import MODEL, SCHEMA, TRAINING, synthetic

from eventjepa import monitor as m
from eventjepa.objectives import prediction_loss

SHORT = TRAINING | {"epochs": 2}


@pytest.fixture(scope="module")
def data():
    torch.set_num_threads(2)
    train, *_ = synthetic(20, 11, always_successful=True)
    return train


def monitor_with(dropout=0.0, kind="jepa"):
    torch.manual_seed(0)
    return m.Monitor(kind, 4, 2, 16, 16, 2, 4, dropout, 32, 8).eval()


def test_target_gets_no_gradient(data):
    monitor = monitor_with().train()
    _, pred, target, mask = monitor.transitions(data)
    assert pred.requires_grad and not target.requires_grad
    prediction_loss(pred[mask], target[mask]).backward()
    assert all(p.grad is None for p in monitor.target.parameters())
    assert all(p.grad is not None for p in monitor.encoder.text.parameters())


def test_target_is_updated_by_ema_once_per_optimiser_step(data, monkeypatch):
    events, real_step, real_ema = [], torch.optim.AdamW.step, m.ema_update

    def step(self, *args, **kwargs):
        events.append("step")
        return real_step(self, *args, **kwargs)

    def ema(target, online, tau):
        events.append("ema")
        before = copy.deepcopy(list(target.parameters()))
        real_ema(target, online, tau)
        assert tau == MODEL["tau"]
        for old, new, live in zip(before, target.parameters(), online.parameters(), strict=True):
            torch.testing.assert_close(new, tau * old + (1 - tau) * live)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(m, "ema_update", ema)
    m.fit_monitor("jepa", data, data, MODEL, SHORT, seed=0)
    assert events == ["step", "ema"] * (len(events) // 2) and len(events) == 2 * 2 * int(np.ceil(len(data) / 32))


def test_both_encoders_have_dropout_off_when_scoring(data):
    monitor = monitor_with(dropout=0.5).train()
    assert monitor.encoder.training and not monitor.target.training
    first = monitor.errors(data)
    assert not any(module.training for module in monitor.modules())
    np.testing.assert_array_equal(first, monitor.errors(data))
    monitor.train()
    scores = m.score_definitions(monitor, data, data, 3)
    np.testing.assert_allclose(scores["mse"], m.prefix_mean(first, 3), rtol=1e-5)


def test_causal_mask_hides_later_steps(data):
    monitor = monitor_with()
    for t in range(1, 5):
        changed = copy.deepcopy(data)
        changed.text[:, t:], changed.agent[:, t:], changed.action[:, t:] = 7.0, 4, 1
        for encoder in (monitor.encoder, monitor.target):
            before, after = encoder(data).detach(), encoder(changed).detach()
            torch.testing.assert_close(before[:, :t], after[:, :t])
            assert not torch.allclose(before[:, t], after[:, t])


def test_padding_is_masked_in_loss_and_score(data):
    monitor = monitor_with()
    lengths = torch.arange(len(data)) % 4 + 2
    clean, dirty = copy.deepcopy(data), copy.deepcopy(data)
    clean.lengths = dirty.lengths = lengths
    pad = ~clean.mask()
    clean.text[pad], clean.agent[pad], clean.action[pad] = 0.0, 0, 0
    dirty.text[pad], dirty.agent[pad], dirty.action[pad] = 9.0, 3, 2

    def loss(f):
        _, pred, target, mask = monitor.transitions(f)
        assert int(mask.sum()) == int((lengths - 1).sum())
        return prediction_loss(pred[mask], target[mask]).item()

    assert loss(clean) == pytest.approx(loss(dirty), rel=1e-5)
    np.testing.assert_allclose(monitor.errors(clean), monitor.errors(dirty), rtol=1e-4)


def test_predictor_receives_the_next_agent(data):
    monitor = monitor_with()
    changed = copy.deepcopy(data)
    changed.agent[:, 2] = 4  # not used by the synthetic data
    before, after = monitor.transitions(data)[1], monitor.transitions(changed)[1]
    torch.testing.assert_close(before[:, 0], after[:, 0])
    assert (before[:, 1] - after[:, 1]).abs().amax(-1).min() > 1e-4
    seen = {}
    hook = monitor.predictor.register_forward_pre_hook(lambda _, args: seen.update(state=args[0], agent=args[1]))
    z = monitor.transitions(data)[0]
    hook.remove()
    assert torch.equal(seen["agent"], data.agent[:, 1:])
    torch.testing.assert_close(seen["state"], z[:, :-1])


def test_score_equals_the_training_loss(data):
    """Same runs, dropout off: the mean score over transitions is the prediction loss."""
    for kind in ("jepa", "next_embedding"):
        monitor = monitor_with(kind=kind)
        short = data.first(m.MAX_K)
        _, pred, target, mask = monitor.transitions(short)
        expected = prediction_loss(pred[mask], target[mask]).item()
        assert np.nanmean(monitor.errors(data)) == pytest.approx(expected, rel=1e-5)


def test_scores_are_comparable_across_run_lengths(data):
    """The error of a transition does not depend on how long the run is or on its batch."""
    monitor = monitor_with()
    full = monitor.errors(data)
    for n in (2, 3, 4, 5):
        cut = monitor.errors(data.first(n))
        np.testing.assert_allclose(cut[:, : n - 1], full[:, : n - 1], rtol=1e-4)
        np.testing.assert_allclose(m.prefix_mean(cut, 4), full[:, : min(n, 4) - 1].mean(1), rtol=1e-4)
    np.testing.assert_allclose(monitor.errors(data.take([3])), full[[3]], rtol=1e-4)


@pytest.mark.parametrize("kind", ["jepa", "next_embedding"])
def test_text_projection_is_trained_and_survives_until_scoring(data, kind):
    states = []
    monitor, history = m.fit_monitor(kind, data, data, MODEL, SHORT, seed=0,
                                     on_epoch=lambda mon, _: states.append(copy.deepcopy(mon.state_dict())))
    torch.manual_seed(0)
    initial = m.Monitor(kind, 4, 2, 16, 16, 2, 4, 0.0, 32, 8).state_dict()
    assert all(p.requires_grad for p in monitor.encoder.text.parameters())
    assert not torch.allclose(states[0]["encoder.text.weight"], initial["encoder.text.weight"], atol=1e-5)
    assert not torch.allclose(states[1]["encoder.text.weight"], states[0]["encoder.text.weight"], atol=1e-5)
    if kind == "jepa":
        assert not torch.equal(states[1]["target.text.weight"], initial["target.text.weight"])
    kept = states[next(h["epoch"] for h in history if h["selected"])]
    monitor.errors(data)
    assert all(torch.equal(v, kept[name]) for name, v in monitor.state_dict().items())


def test_score_definitions_on_known_errors(data):
    monitor = monitor_with()
    errors = monitor.errors(data)
    scores = m.score_definitions(monitor, data, data, 4)
    assert tuple(scores) == m.SCORES
    np.testing.assert_allclose(scores["last"], errors[:, 2], rtol=1e-4)
    np.testing.assert_allclose(scores["maximum"], errors.max(1), rtol=1e-4)
    assert scores["standardised"].mean() == pytest.approx(1.0, abs=0.02)  # its own reference runs
    assert (scores["cosine"] >= 0).all() and (scores["cosine"] <= 2).all()
    _, _, _, runs, vectors = synthetic(1, 5)
    one = m.score_definitions(monitor, data, m.build_features([runs[0][:1], runs[1]], vectors, SCHEMA), 3)
    assert all(np.isnan(v[0]) and np.isfinite(v[1]) for v in one.values())
