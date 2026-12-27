"""JEPA pretraining and embedding extraction."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch

from .data import EncodedCase, collate, valid_mask
from .model import Encoder, Predictor
from .objectives import (
    covariance_penalty,
    ema_update,
    embedding_std,
    is_collapsed,
    participation_ratio,
    prediction_loss,
    variance_penalty,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> str:
    if name == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name not in ("cpu", "mps"):
        raise ValueError(f"unknown device {name!r}")
    return name


def batches(n: int, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for i in range(0, n, batch_size):
        yield order[i : i + batch_size]


def jepa_loss(
    online, target, predictor, batch, horizons, var_weight, cov_weight,
    pred_weight: float = 1.0, permute=None, regulariser=None,
):
    """Total loss and its terms for one batch.

    The prediction term is averaged over all valid (position, horizon) pairs. The
    regulariser acts on the online embeddings of all real events in the batch.

    ``permute(n)`` returns a permutation of ``n`` indices that is applied to the targets of all
    pairs in the batch (the shuffled-target control). ``regulariser(z, mask)`` replaces the
    variance and covariance penalties and returns a weighted term.
    """
    z = online(batch)
    with torch.no_grad():
        z_target = target(batch)
    n = z.shape[1]
    mask = valid_mask(batch["lengths"], n)
    preds, targets = [], []
    for h in horizons:
        if h >= n:
            continue
        keep = mask[:, h:]  # t + h is a real event, hence so are t and t + 1
        action = (batch["activity"][:, 1 : n - h + 1], batch["resource"][:, 1 : n - h + 1])
        preds.append(predictor(z[:, : n - h], h, *action)[keep])
        targets.append(z_target[:, h:][keep])
    goal = torch.cat(targets)
    if permute is not None:
        goal = goal[permute(len(goal))]
    pred_term = prediction_loss(torch.cat(preds), goal)
    with torch.no_grad():  # the error of the best constant prediction, to judge pred_term by
        spread = goal.var(dim=0, unbiased=False).mean()
    flat = z[mask]
    if regulariser is not None:
        reg_term = regulariser(z, mask)
        total = pred_weight * pred_term + reg_term
        return total, {"loss": total, "prediction": pred_term, "regulariser": reg_term, "target_variance": spread}
    var_term, cov_term = variance_penalty(flat), covariance_penalty(flat)
    total = pred_weight * pred_term + var_weight * var_term + cov_weight * cov_term
    return total, {"loss": total, "prediction": pred_term, "variance": var_term, "covariance": cov_term, "target_variance": spread}


@torch.no_grad()
def embed(encoder, cases, device="cpu", last_only=True, batch_size=256) -> torch.Tensor:
    """Embeddings on the CPU: the last position of each case, or every real position."""
    was_training = encoder.training
    encoder.eval()
    out = []
    for i in range(0, len(cases), batch_size):
        batch = collate(cases[i : i + batch_size], device, encoder.max_len)
        z = encoder(batch)
        if last_only:
            out.append(z[torch.arange(len(z), device=z.device), batch["lengths"] - 1].cpu())
        else:
            out.append(z[valid_mask(batch["lengths"], z.shape[1])].cpu())
    encoder.train(was_training)
    return torch.cat(out)


@dataclass
class PretrainResult:
    encoder: Encoder  # the online encoder
    history: list[dict]  # one record per epoch
    collapsed: bool


def pretrain(
    encoder: Encoder,
    cases: list[EncodedCase],
    seed: int,
    device: str = "cpu",
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    tau: float = 0.99,
    horizons=(1, 2, 4),
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
    predictor_hidden: int = 128,
    use_action: bool = False,
    collapse_threshold: float = 0.1,
) -> PretrainResult:
    """Train ``encoder`` in place.

    Embedding statistics are computed after each epoch on every event of the pretraining
    cases with dropout off. The run is collapsed if the mean standard deviation is below
    the threshold after any epoch.
    """
    cases = [c for c in cases if len(c) > min(horizons)]
    if not cases:
        raise ValueError("no case is long enough for the shortest horizon")
    predictor = Predictor(
        encoder.width,
        max(horizons),
        predictor_hidden,
        use_action,
        encoder.activity.num_embeddings,
        encoder.resource.num_embeddings,
    )
    encoder.to(device)
    predictor.to(device)
    target = copy.deepcopy(encoder).requires_grad_(False).eval()
    params = [*encoder.parameters(), *predictor.parameters()]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(epochs):
        encoder.train()
        sums, seen = {}, 0
        for idx in batches(len(cases), batch_size, rng):
            batch = collate([cases[i] for i in idx], device, encoder.max_len)
            loss, terms = jepa_loss(
                encoder, target, predictor, batch, horizons, var_weight, cov_weight
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            ema_update(target, encoder, tau)
            seen += len(idx)
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(idx)
        z = embed(encoder, cases, device, last_only=False)
        std = embedding_std(z)
        record = {"epoch": epoch, **{k: v / seen for k, v in sums.items()}}
        record["embedding_std_min"] = std.min().item()
        record["embedding_std_mean"] = std.mean().item()
        record["participation_ratio"] = participation_ratio(z)
        record["collapsed"] = is_collapsed(record["embedding_std_mean"], collapse_threshold)
        history.append(record)
    encoder.eval()
    return PretrainResult(encoder, history, any(r["collapsed"] for r in history))
