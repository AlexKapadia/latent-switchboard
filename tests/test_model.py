import copy

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from eventjepa.data import Featurizer, collate, make_synthetic_log
from eventjepa.model import Encoder, Predictor
from eventjepa.objectives import (
    covariance_penalty, ema_update, embedding_std, is_collapsed, participation_ratio, prediction_loss,
    variance_penalty,
)
from eventjepa.train import embed, jepa_loss, pretrain, seed_everything


@pytest.fixture
def cases():
    log = make_synthetic_log(30, seed=0)
    return Featurizer(log).encode(log)


def small_encoder():
    seed_everything(0)
    return Encoder(10, 8, width=16, depth=1, heads=2, max_len=32)


def constant_networks(value=0.7):
    """An encoder and a predictor that output the same constant vector everywhere."""
    encoder, predictor = small_encoder(), Predictor(16, 4)
    with torch.no_grad():
        for p in [*encoder.parameters(), *predictor.parameters()]:
            p.zero_()
        encoder.norm.bias.fill_(value)
        predictor.net[-1].bias.fill_(value)
    return encoder, predictor


@settings(deadline=None)
@given(st.floats(0, 1), st.integers(0, 1000))
def test_ema_formula_and_bounds(tau, seed):
    torch.manual_seed(seed)
    target, online = torch.nn.Linear(4, 3).double(), torch.nn.Linear(4, 3).double()
    before, online_before = copy.deepcopy(target), copy.deepcopy(online)
    ema_update(target, online, tau)
    for new, t, o, o0 in zip(*(m.parameters() for m in (target, before, online, online_before))):
        torch.testing.assert_close(new, tau * t + (1 - tau) * o)
        assert (new >= torch.minimum(t, o) - 1e-12).all()
        assert (new <= torch.maximum(t, o) + 1e-12).all()
        assert torch.equal(o, o0)


@pytest.mark.parametrize("tau, expected", [(1.0, "target"), (0.0, "online")])
def test_ema_endpoints(tau, expected):
    target, online = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
    want = copy.deepcopy({"target": target, "online": online}[expected])
    ema_update(target, online, tau)
    for a, b in zip(target.parameters(), want.parameters()):
        assert torch.equal(a, b)


@settings(deadline=None)
@given(st.lists(st.floats(0, 5), min_size=1, max_size=8), st.integers(0, 1000))
def test_variance_penalty(stds, seed):
    """Zero if every std is at least 1; positive if any is below 1 by more than eps allows."""
    torch.manual_seed(seed)
    z = torch.randn(50, len(stds), dtype=torch.float64)
    z = (z - z.mean(0)) / z.std(0) * torch.tensor(stds, dtype=torch.float64)
    penalty = variance_penalty(z)
    assert penalty >= 0
    if min(stds) >= 1:
        assert penalty == 0
    elif min(stds) < 0.9999:  # eps = 1e-4 lets a std in [sqrt(1 - eps), 1) pass
        assert penalty > 0


def test_variance_penalty_value():
    assert variance_penalty(torch.zeros(5, 3)).item() == pytest.approx(0.99)


def test_covariance_penalty_matches_numpy():
    z = torch.randn(40, 5, dtype=torch.float64)
    cov = np.cov(z.numpy(), rowvar=False)
    want = ((cov - np.diag(np.diag(cov))) ** 2).sum() / 5
    assert covariance_penalty(z).item() == pytest.approx(want)


def test_participation_ratio():
    z = torch.randn(20000, 4)
    assert participation_ratio(z) == pytest.approx(4, abs=0.05)
    assert participation_ratio(z[:, :1] @ torch.ones(1, 4)) == pytest.approx(1, abs=1e-4)
    assert participation_ratio(torch.ones(10, 4)) == 0


def test_target_gets_no_gradient():
    pred, target = torch.randn(3, 2, requires_grad=True), torch.randn(3, 2, requires_grad=True)
    prediction_loss(pred, target).backward()
    assert pred.grad is not None and target.grad is None


def test_constant_encoder_has_zero_loss_without_regulariser(cases):
    encoder, predictor = constant_networks()
    batch = collate(cases)
    args = (encoder, copy.deepcopy(encoder), predictor, batch, (1, 2, 4))
    assert jepa_loss(*args, var_weight=0, cov_weight=0)[0].item() == 0
    assert jepa_loss(*args, var_weight=1, cov_weight=0)[0].item() == pytest.approx(0.99)


def test_collapse_detector(cases):
    encoder, _ = constant_networks()
    z = embed(encoder, cases, last_only=False)
    assert embedding_std(z).max() < 1e-6
    assert is_collapsed(embedding_std(z).mean().item(), 0.1)
    assert is_collapsed(float("nan"), 0.1)
    assert not is_collapsed(embedding_std(torch.randn(100, 4)).mean().item(), 0.1)


def test_pretrain_flags_a_collapsed_run(cases):
    kwargs = dict(seed=0, epochs=1, var_weight=0, cov_weight=0)
    assert pretrain(constant_networks()[0], cases, **kwargs, lr=0).collapsed
    assert not pretrain(small_encoder(), cases, **kwargs).collapsed


@pytest.mark.parametrize("use_action", [False, True])
def test_pretrain_reduces_the_loss(cases, use_action):
    history = pretrain(small_encoder(), cases, seed=0, epochs=8, batch_size=10, use_action=use_action).history
    assert len(history) == 8
    assert history[-1]["loss"] < history[0]["loss"]
    for key in ("prediction", "variance", "covariance", "embedding_std_min", "embedding_std_mean",
                "participation_ratio"):
        assert np.isfinite(history[-1][key])


def test_jepa_loss_pairs_the_right_positions(cases):
    """The loss equals a direct loop over cases, horizons and positions."""
    encoder, target = small_encoder().eval(), Encoder(10, 8, width=16, depth=1, heads=2, max_len=32).eval()
    predictor = Predictor(16, 4, use_action=True, n_activities=10, n_resources=8)
    batch = collate(cases)
    got = jepa_loss(encoder, target, predictor, batch, (1, 2, 4), 0, 0)[0].item()
    errors = []
    with torch.no_grad():
        for c in cases:
            single = collate([c])
            z, zt = encoder(single)[0], target(single)[0]
            for h in (1, 2, 4):
                for t in range(len(c) - h):
                    pred = predictor(z[t], h, single["activity"][0, t + 1], single["resource"][0, t + 1])
                    errors.append(((pred - zt[t + h]) ** 2).mean().item())
    assert got == pytest.approx(np.mean(errors), rel=1e-4)


def test_encoder_is_causal_and_ignores_padding(cases):
    encoder = small_encoder().eval()
    batch = collate(cases)
    z = encoder(batch)
    changed = {k: v.clone() for k, v in batch.items()}
    changed["activity"][:, 5:] = 3
    changed["resource"][:, 5:] = 2
    changed["times"][:, 5:] = 9.0
    z2 = encoder(changed)
    torch.testing.assert_close(z[:, :5], z2[:, :5])
    assert not torch.allclose(z[:, 5], z2[:, 5])
    alone = encoder(collate(cases[:1]))[0]
    torch.testing.assert_close(alone, z[0, : len(alone)], atol=1e-5, rtol=1e-4)
