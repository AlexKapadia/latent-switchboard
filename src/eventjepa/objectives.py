"""Loss terms and embedding statistics. Variances use the n - 1 denominator."""

from __future__ import annotations

import torch


def prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error against the stop-gradient target embedding."""
    return ((pred - target.detach()) ** 2).mean()


@torch.no_grad()
def ema_update(target: torch.nn.Module, online: torch.nn.Module, tau: float) -> None:
    """In place: target = tau * target + (1 - tau) * online, for every parameter."""
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be in [0, 1]")
    for t, o in zip(target.parameters(), online.parameters(), strict=True):
        t.copy_(tau * t + (1 - tau) * o)


def covariance(z: torch.Tensor) -> torch.Tensor:
    """Covariance matrix of the rows of ``z`` (n, width)."""
    if z.shape[0] < 2:
        raise ValueError("need at least two embeddings")
    centred = z - z.mean(dim=0)
    return centred.T @ centred / (z.shape[0] - 1)


def variance_penalty(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Mean over dimensions of max(0, 1 - sqrt(var_j + eps))."""
    return torch.relu(1 - torch.sqrt(z.var(dim=0) + eps)).mean()


def covariance_penalty(z: torch.Tensor) -> torch.Tensor:
    """Sum of squared off-diagonal covariances divided by the width."""
    cov = covariance(z)
    off_diagonal = cov - torch.diag(torch.diagonal(cov))
    return (off_diagonal**2).sum() / z.shape[1]


def embedding_std(z: torch.Tensor) -> torch.Tensor:
    """Standard deviation of each dimension, without eps."""
    return z.std(dim=0)


def participation_ratio(z: torch.Tensor) -> float:
    """trace(C)^2 / trace(C^2), between 1 and the width; 0 for a constant embedding."""
    cov = covariance(z)
    denominator = (cov**2).sum()  # trace(C C) for symmetric C
    if denominator == 0:
        return 0.0
    return float(torch.trace(cov) ** 2 / denominator)


def is_collapsed(mean_std: float, threshold: float) -> bool:
    """True when the mean embedding standard deviation is below the threshold or NaN."""
    return not mean_std >= threshold
