"""Causal transformer encoder and JEPA predictor."""

from __future__ import annotations

import torch
from torch import nn

from .data import PAD_ID


class Encoder(nn.Module):
    """One state embedding per position; position t sees events 0..t only.

    Batches are right-padded, so with the causal mask padding never reaches a real
    position and no padding mask is needed. Outputs at padded positions are meaningless.
    """

    def __init__(
        self,
        n_activities: int,
        n_resources: int,
        width: int = 64,
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        max_len: int = 64,
    ):
        super().__init__()
        self.width = width
        self.max_len = max_len
        self.activity = nn.Embedding(n_activities, width, padding_idx=PAD_ID)
        self.resource = nn.Embedding(n_resources, width, padding_idx=PAD_ID)
        self.times = nn.Linear(2, width)
        self.position = nn.Embedding(max_len, width)
        nn.init.normal_(self.position.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, batch: dict) -> torch.Tensor:
        n = batch["activity"].shape[1]
        if n > self.max_len:
            raise ValueError(f"sequence length {n} exceeds max_len {self.max_len}")
        device = batch["activity"].device
        x = (
            self.activity(batch["activity"])
            + self.resource(batch["resource"])
            + self.times(batch["times"])
            + self.position(torch.arange(n, device=device))
        )
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)
        return self.norm(self.blocks(x, mask=causal))


class Predictor(nn.Module):
    """Predicts the embedding at t + h from the state at t and the horizon h.

    With ``use_action`` it also takes the ids of the activity and resource at t + 1.
    """

    def __init__(
        self,
        width: int,
        max_horizon: int,
        hidden: int = 128,
        use_action: bool = False,
        n_activities: int = 0,
        n_resources: int = 0,
    ):
        super().__init__()
        self.use_action = use_action
        self.horizon = nn.Embedding(max_horizon + 1, width)
        if use_action:
            self.next_activity = nn.Embedding(n_activities, width, padding_idx=PAD_ID)
            self.next_resource = nn.Embedding(n_resources, width, padding_idx=PAD_ID)
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, state, horizon: int, next_activity=None, next_resource=None):
        x = state + self.horizon.weight[horizon]
        if self.use_action:
            if next_activity is None or next_resource is None:
                raise ValueError("an action-conditioned predictor needs the next ids")
            x = x + self.next_activity(next_activity) + self.next_resource(next_resource)
        return self.net(x)
