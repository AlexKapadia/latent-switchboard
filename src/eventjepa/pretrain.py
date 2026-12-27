"""Pretraining objectives on event sequences, all on the same causal encoder.

``Cases`` holds the sequences of one part of a log as padded arrays. Every objective turns a
list of case indices into a loss. ``pretrain`` runs any of them with early stopping on the
validation value of the same loss.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import valid_mask
from .model import Encoder, Predictor
from .objectives import (
    byol_loss, ema_update, embedding_std, is_collapsed, participation_ratio, random_directions, sigreg,
)
from .train import batches, jepa_loss, seed_everything

COLLAPSE_THRESHOLD = 0.05  # PREREGISTRATION.md section 6
SIGREG_DIRECTIONS = 256
JEPA_VARIANTS = ("jepa", "jepa_random_predictor", "jepa_shuffled_target", "regulariser_only", "jepa_sigreg")
OBJECTIVES = (*JEPA_VARIANTS, "masked", "next_event", "byol")


@dataclass(frozen=True)
class Task:
    """``kind``: ``binary`` (target 0 or 1; the prediction is a probability), ``multiclass`` (target
    and prediction are class ids below ``n_classes``) or ``regression`` (target and prediction in
    days; models are fitted to log(1 + days))."""

    name: str
    kind: str = "binary"
    n_classes: int = 2

    def __post_init__(self):
        if self.kind not in ("binary", "multiclass", "regression"):
            raise ValueError(f"unknown task kind {self.kind!r}")


@dataclass
class Cases:
    """Padded sequences of one part of a log; row = case, column = event position."""

    ids: np.ndarray
    activity: np.ndarray  # (n, L) int64
    resource: np.ndarray  # (n, L) int64
    elapsed: np.ndarray  # (n, L) float64, seconds since the first event
    length: np.ndarray  # (n,) events that any usable prefix may contain
    pretrain_length: np.ndarray  # (n,) events that pretraining may see
    strata: np.ndarray  # (n,) str: classes for the stratified draw of labelled cases
    target: np.ndarray  # (n, L, tasks) float32 label of the prefix ending here, NaN if none
    usable: np.ndarray  # (n, L, tasks) bool: the prefix ending here is scored for the task

    def __len__(self) -> int:
        return len(self.ids)

    def take(self, rows) -> "Cases":
        return Cases(**{k: v[rows] for k, v in vars(self).items()})


def raw_times(elapsed: np.ndarray) -> np.ndarray:
    """log(1 + seconds) since the previous event and since the case start (cf. data.log_times)."""
    gaps = np.diff(elapsed, axis=-1, prepend=elapsed[..., :1])
    return np.log1p(np.stack([np.maximum(gaps, 0), elapsed], axis=-1))


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, cases: Cases) -> "Scaler":
        t = raw_times(cases.elapsed)[np.arange(cases.activity.shape[1]) < cases.length[:, None]]
        return cls(t.mean(axis=0), np.maximum(t.std(axis=0), 1e-6))

    def __call__(self, elapsed: np.ndarray) -> np.ndarray:
        return ((raw_times(elapsed) - self.mean) / self.std).astype(np.float32)


def make_batch(activity, resource, elapsed, lengths, scaler: Scaler) -> dict:
    """Encoder input, trimmed to the longest sequence, with zeros after each sequence's end."""
    n = int(lengths.max())
    inside = np.arange(n) < lengths[:, None]
    return {
        "activity": torch.from_numpy(activity[:, :n] * inside),
        "resource": torch.from_numpy(resource[:, :n] * inside),
        "times": torch.from_numpy(scaler(elapsed[:, :n]) * inside[..., None].astype(np.float32)),
        "lengths": torch.from_numpy(lengths.astype(np.int64)),
    }


@torch.no_grad()
def embed_cases(encoder: Encoder, cases: Cases, scaler: Scaler, batch_size: int = 512) -> np.ndarray:
    """(n, L, width) embeddings with dropout off; positions past a case's length are zero."""
    encoder.eval()
    out = np.zeros((*cases.activity.shape, encoder.width), dtype=np.float32)
    for i in range(0, len(cases), batch_size):
        c = cases.take(slice(i, i + batch_size))
        batch = make_batch(c.activity, c.resource, c.elapsed, c.length, scaler)
        z = encoder(batch)
        out[i : i + batch_size, : z.shape[1]] = (z * valid_mask(batch["lengths"], z.shape[1])[..., None]).numpy()
    return out


# --------------------------------------------------------------------------------------
# Augmentations of van Straten et al. 2025 (arXiv:2507.18293), sections 4.1 and 4.2
# --------------------------------------------------------------------------------------


@dataclass
class Patterns:
    """Statistical patterns mined from the training sequences."""

    insertions: dict = field(default_factory=dict)  # (B, C) -> [pi, ...]
    deletions: set = field(default_factory=set)  # (B, pi, C)
    replacements: dict = field(default_factory=dict)  # (D, E) -> [rho, ...], at least two
    activities: list = field(default_factory=list)


def mine_patterns(sequences: list[list[int]], threshold: float = 1e-4, longest: int = 4) -> Patterns:
    """The paper's mining with its published settings: alpha = beta = gamma = delta = 1e-4 and at
    most 4 intermediate activities. alpha, gamma, delta are shares of cases, beta of transitions."""
    n = len(sequences)
    in_cases: dict = {}
    for s in sequences:
        for a in set(s):
            in_cases[a] = in_cases.get(a, 0) + 1
    common = {a for a, c in in_cases.items() if c >= threshold * n}
    kept = [s for s in sequences if common.issuperset(s)]
    direct: dict = {}
    between: dict = {}
    for s in kept:
        for pair in zip(s, s[1:]):
            direct[pair] = direct.get(pair, 0) + 1
        found = {
            (s[i], tuple(s[i + 1 : j]), s[j])
            for i in range(len(s)) for j in range(i + 2, min(i + longest + 2, len(s)))
        }
        for f in found:
            between[f] = between.get(f, 0) + 1
    transitions = sum(direct.values())
    frequent = {p for p, c in direct.items() if c >= threshold * transitions}
    out = Patterns(activities=sorted(common))
    for (b, middle, c), count in sorted(between.items()):
        if count >= threshold * len(kept):
            out.replacements.setdefault((b, c), []).append(middle)
            if (b, c) in frequent:
                out.insertions.setdefault((b, c), []).append(middle)
                out.deletions.add((b, middle, c))
    out.replacements = {k: v for k, v in out.replacements.items() if len(v) > 1}
    return out


def splice(events: list[tuple], start: int, stop: int, new: tuple) -> list[tuple]:
    """Replace events[start:stop] by the activities ``new``.

    The paper augments activity labels only. Here a new event takes resource and time from the
    event it stands in for, or from the last event before it, so that time never runs backwards.
    """
    last = stop - 1 if stop > start else max(start - 1, 0)
    middle = [(a, *events[min(start + j, last)][1:]) for j, a in enumerate(new)]
    return events[:start] + middle + events[stop:]


def augment_once(events: list[tuple], patterns: Patterns, rng: random.Random, longest: int = 4) -> list[tuple]:
    """One transformation: a statistical one, chosen uniformly among those that apply, else a
    random insertion, deletion or replacement."""
    s = [e[0] for e in events]
    n = len(s)
    sites: dict = {"insert": [], "delete": [], "replace": []}
    for i in range(n - 1):
        if (s[i], s[i + 1]) in patterns.insertions:
            sites["insert"].append((i, i + 1))
        for j in range(i + 2, min(i + longest + 2, n)):
            if (s[i], s[j]) in patterns.replacements:
                sites["replace"].append((i, j))
            if (s[i], tuple(s[i + 1 : j]), s[j]) in patterns.deletions:
                sites["delete"].append((i, j))
    options = [k for k, v in sites.items() if v]
    if options:
        kind = rng.choice(options)
        i, j = rng.choice(sites[kind])
        if kind == "insert":
            return splice(events, j, j, rng.choice(patterns.insertions[s[i], s[j]]))
        if kind == "delete":
            return splice(events, i + 1, j, ())
        others = [m for m in patterns.replacements[s[i], s[j]] if m != tuple(s[i + 1 : j])]
        return splice(events, i + 1, j, rng.choice(others))
    kind = rng.choice(["insert", "replace"] + (["delete"] if n > 1 else []))
    at = rng.randrange(n)
    if kind == "delete":
        return splice(events, at, at + 1, ())
    new = (rng.choice(patterns.activities),)
    return splice(events, at + 1, at + 1, new) if kind == "insert" else splice(events, at, at + 1, new)


def two_views(events: list[tuple], patterns: Patterns, rng: random.Random, n_transforms: int):
    """Two views with different activity sequences (up to 30 trials, as in the paper)."""

    def view():
        out = events
        for _ in range(n_transforms):
            out = augment_once(out, patterns, rng)
        return out

    first = view()
    for _ in range(30):
        second = view()
        if [e[0] for e in second] != [e[0] for e in first]:
            break
    return first, second


# --------------------------------------------------------------------------------------
# Objectives
# --------------------------------------------------------------------------------------


class Objective(nn.Module):
    """``loss(cases, rows, noise)`` gives the total and its terms.

    ``noise`` is a ``torch.Generator`` for masks, permutations, directions and augmentations, so
    that the validation loss can be computed with the same draws after every epoch.
    """

    min_length = 1

    def __init__(self, encoder: Encoder, scaler: Scaler):
        super().__init__()
        self.encoder = encoder
        self.scaler = scaler

    def batch(self, cases: Cases, rows) -> dict:
        c = cases.take(rows)
        return make_batch(c.activity, c.resource, c.elapsed, c.pretrain_length, self.scaler)

    def trainable(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def after_step(self) -> None:
        pass


class Jepa(Objective):
    """Future-latent prediction and its controls (``JEPA_VARIANTS``)."""

    def __init__(self, encoder, scaler, variant: str, tau: float, horizons, weights=None, sigreg_weight=None):
        super().__init__(encoder, scaler)
        self.variant, self.tau, self.horizons = variant, tau, tuple(horizons)
        self.min_length = min(self.horizons) + 1
        self.predictor = Predictor(encoder.width, max(self.horizons))
        if variant == "jepa_random_predictor":
            self.predictor.requires_grad_(False)
        self.target = copy.deepcopy(encoder).requires_grad_(False)
        self.sigreg_weight = sigreg_weight
        if variant == "jepa_sigreg":
            self.weights = (1 - sigreg_weight, 0.0, 0.0)  # LeJEPA Eq. 9
        else:
            self.weights = tuple(weights)
        if variant == "regulariser_only":
            self.weights = (0.0, *self.weights[1:])

    def loss(self, cases, rows, noise):
        self.target.eval()
        permute = regulariser = None
        if self.variant == "jepa_shuffled_target":
            def permute(n):
                return torch.randperm(n, generator=noise)
        if self.variant == "jepa_sigreg":
            def regulariser(z, mask):
                # One random position per case, so that the statistic's factor n is the number of
                # cases in the batch, the scale for which the paper's weight was chosen.
                lengths = mask.sum(dim=1)
                at = (torch.rand(len(z), generator=noise) * lengths).long()
                directions = random_directions(z.shape[-1], SIGREG_DIRECTIONS, noise)
                return self.sigreg_weight * sigreg(z[torch.arange(len(z)), at], directions)
        pred, var, cov = self.weights
        return jepa_loss(
            self.encoder, self.target, self.predictor, self.batch(cases, rows), self.horizons,
            var, cov, pred_weight=pred, permute=permute, regulariser=regulariser,
        )

    def after_step(self):
        ema_update(self.target, self.encoder, self.tau)


def draw_mask(lengths: torch.Tensor, n: int, rate: float, noise: torch.Generator) -> torch.Tensor:
    """Each real event is masked with probability ``rate``; every case has at least one."""
    u = torch.rand(len(lengths), n, generator=noise).masked_fill(~valid_mask(lengths, n), 2.0)
    return (u < rate) | (u == u.min(dim=1, keepdim=True).values)


class Masked(Objective):
    """Predict activity, resource and time features of masked events from their own position.

    The encoder stays causal, so a masked event is predicted from the (partly masked) past.
    """

    def __init__(self, encoder, scaler, mask_rate: float, n_activities: int, n_resources: int):
        super().__init__(encoder, scaler)
        self.mask_rate = mask_rate
        self.activity = nn.Linear(encoder.width, n_activities)
        self.resource = nn.Linear(encoder.width, n_resources) if encoder.resource is not None else None
        self.times = nn.Linear(encoder.width, 2)

    def loss(self, cases, rows, noise):
        batch = self.batch(cases, rows)
        masked = draw_mask(batch["lengths"], batch["activity"].shape[1], self.mask_rate, noise)
        z = self.encoder({**batch, "masked": masked})[masked]
        terms = {
            "activity": F.cross_entropy(self.activity(z), batch["activity"][masked]),
            "times": F.mse_loss(self.times(z), batch["times"][masked]),
        }
        if self.resource is not None:
            terms["resource"] = F.cross_entropy(self.resource(z), batch["resource"][masked])
        total = sum(terms.values())
        return total, {"loss": total, **terms}


class NextEvent(Objective):
    min_length = 2

    def __init__(self, encoder, scaler, n_activities: int):
        super().__init__(encoder, scaler)
        self.head = nn.Linear(encoder.width, n_activities)

    def loss(self, cases, rows, noise):
        batch = self.batch(cases, rows)
        z = self.encoder(batch)[:, :-1]
        keep = valid_mask(batch["lengths"], batch["activity"].shape[1])[:, 1:]
        total = F.cross_entropy(self.head(z[keep]), batch["activity"][:, 1:][keep])
        return total, {"loss": total}


def _mlp(width: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Linear(hidden, width))


class Byol(Objective):
    """BYOL on two augmented views of a random prefix of each case; symmetrised loss.

    The paper makes every prefix a training example. One random prefix per case and epoch keeps
    the number of update steps equal to the other objectives.
    """

    STRENGTH = {"low": 1, "high": 2}  # transformations per view

    def __init__(self, encoder, scaler, tau: float, strength: str, patterns: Patterns):
        super().__init__(encoder, scaler)
        self.tau, self.patterns, self.n_transforms = tau, patterns, self.STRENGTH[strength]
        self.online = nn.ModuleDict({"encoder": encoder, "projector": _mlp(encoder.width)})
        self.predictor = _mlp(encoder.width)
        self.target = copy.deepcopy(self.online).requires_grad_(False)

    def views(self, cases, rows, noise) -> list[dict]:
        rng = random.Random(int(torch.randint(2**62, (1,), generator=noise)))
        limit = cases.activity.shape[1]
        pairs = []
        for i in rows:
            k = rng.randint(1, int(cases.pretrain_length[i]))
            events = list(zip(cases.activity[i, :k].tolist(), cases.resource[i, :k].tolist(),
                              cases.elapsed[i, :k].tolist()))
            pairs.append(two_views(events, self.patterns, rng, self.n_transforms))
        out = []
        for views in zip(*pairs):
            lengths = np.array([min(len(v), limit) for v in views])
            arrays = [np.zeros((len(views), limit), dtype=t) for t in (np.int64, np.int64, np.float64)]
            for r, v in enumerate(views):
                for array, column in zip(arrays, zip(*v[:limit])):
                    array[r, : len(column)] = column
            out.append(make_batch(*arrays, lengths, self.scaler))
        return out

    @staticmethod
    def project(networks, batch):
        z = networks["encoder"](batch)[torch.arange(len(batch["lengths"])), batch["lengths"] - 1]
        return networks["projector"](z)

    def loss(self, cases, rows, noise):
        self.target["encoder"].eval()  # no dropout; the projector's batch norm follows the mode
        views = self.views(cases, rows, noise)
        predicted = [self.predictor(self.project(self.online, v)) for v in views]
        with torch.no_grad():
            goals = [self.project(self.target, v) for v in views]
        total = byol_loss(predicted[0], goals[1]) + byol_loss(predicted[1], goals[0])
        # the loss is a squared distance between unit vectors; this is the same for the best constant
        spread = sum(F.normalize(g, dim=-1).var(dim=0, unbiased=False).sum() for g in goals)
        return total, {"loss": total, "prediction": total, "target_variance": spread}

    def after_step(self):
        ema_update(self.target, self.online, self.tau)


def build_objective(name: str, encoder, scaler, cfg: dict, train: Cases, n_activities: int, n_resources: int):
    if name in JEPA_VARIANTS:
        return Jepa(encoder, scaler, name, cfg["tau"], cfg["horizons"], cfg.get("weights"), cfg.get("sigreg_weight"))
    if name == "masked":
        return Masked(encoder, scaler, cfg["mask_rate"], n_activities, n_resources)
    if name == "next_event":
        return NextEvent(encoder, scaler, n_activities)
    if name == "byol":
        sequences = [a[:n].tolist() for a, n in zip(train.activity, train.pretrain_length)]
        return Byol(encoder, scaler, cfg["tau"], cfg["augmentation"], mine_patterns(sequences))
    raise ValueError(f"unknown objective {name!r}")


# --------------------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------------------


STOP_RULES = ("loss", "normalised", "fixed")


def stopping_value(record: dict, rule: str) -> float:
    """The number whose minimum picks the epoch. ``loss``: the validation loss (pre-registered).
    ``normalised``: validation prediction loss over the variance of its targets, for objectives
    whose targets are learned; the raw loss rises when the targets spread. ``fixed``: the last epoch."""
    if rule == "loss":
        return record["val_loss"]
    if rule == "normalised":
        if "val_target_variance" not in record:
            raise ValueError("the targets of this objective are data, so its loss needs no normalising")
        return record["val_prediction"] / max(record["val_target_variance"], 1e-12)
    if rule == "fixed":
        return -record["epoch"]
    raise ValueError(f"unknown stopping rule {rule!r}")


@dataclass
class Pretrained:
    encoder: Encoder
    history: list[dict]
    best_epoch: int
    void: bool


def embedding_statistics(encoder, cases: Cases, scaler: Scaler) -> dict:
    """Spread of the embeddings of all prefixes that pretraining may see.

    ``embedding_std_within_position`` averages over positions the spread across cases at one
    position. It is reported because an encoder that only tracks the position is useless and
    still has a healthy overall spread.
    """
    z = embed_cases(encoder, cases, scaler)
    inside = np.arange(z.shape[1]) < np.minimum(cases.pretrain_length, cases.length)[:, None]
    flat = torch.from_numpy(z[inside])
    std = embedding_std(flat)
    counts = inside.sum(axis=0)
    within = [z[inside[:, k], k].std(axis=0, ddof=1).mean() for k in range(z.shape[1]) if counts[k] > 1]
    return {
        "embedding_std_min": std.min().item(),
        "embedding_std_mean": std.mean().item(),
        "embedding_std_within_position": float(np.average(within, weights=counts[counts > 1])),
        "participation_ratio": participation_ratio(flat),
    }


def pretrain(
    objective: Objective, train: Cases, val: Cases, seed: int, lr: float, max_epochs: int = 50,
    patience: int = 5, batch_size: int = 256, weight_decay: float = 1e-4, stop: str = "loss",
) -> Pretrained:
    """Train, stop when ``stopping_value`` (by default the validation loss) has not improved for ``patience`` epochs, and return
    the encoder of the best epoch. No label is used. Void if the mean embedding standard
    deviation on validation cases is below the threshold after any epoch."""
    train_rows = np.flatnonzero(train.pretrain_length >= objective.min_length)
    val_rows = np.flatnonzero(val.pretrain_length >= objective.min_length)
    if not len(train_rows) or not len(val_rows):
        raise ValueError("no case is long enough for this objective")
    optimiser = torch.optim.AdamW(objective.trainable(), lr=lr, weight_decay=weight_decay)
    order = np.random.default_rng(seed)
    noise = torch.Generator().manual_seed(seed)
    encoder = objective.encoder
    history, best, best_state, best_epoch = [], np.inf, None, -1
    for epoch in range(max_epochs):
        objective.train()
        sums, seen = {}, 0
        for idx in batches(len(train_rows), batch_size, order):
            if len(idx) < 2:
                continue  # batch norm and variances need two cases
            total, terms = objective.loss(train, train_rows[idx], noise)
            optimiser.zero_grad()
            total.backward()
            optimiser.step()
            objective.after_step()
            seen += len(idx)
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(idx)
        record = {"epoch": epoch, **{f"train_{k}": v / seen for k, v in sums.items()}}
        objective.eval()
        fixed = torch.Generator().manual_seed(12345)  # the same draws after every epoch
        sums, seen = {}, 0
        with torch.no_grad():
            for i in range(0, len(val_rows), batch_size):
                rows = val_rows[i : i + batch_size]
                if len(rows) < 2:
                    continue
                for k, v in objective.loss(val, rows, fixed)[1].items():
                    sums[k] = sums.get(k, 0.0) + v.item() * len(rows)
                seen += len(rows)
        record |= {f"val_{k}": v / seen for k, v in sums.items()}
        record |= embedding_statistics(encoder, val, objective.scaler)
        record["collapsed"] = is_collapsed(record["embedding_std_mean"], COLLAPSE_THRESHOLD)
        history.append(record)
        value = stopping_value(record, stop)
        if value < best:
            best, best_epoch = value, epoch
            best_state = copy.deepcopy(encoder.state_dict())
        elif epoch - best_epoch >= patience:
            break
    if best_state is not None:  # None only if every validation loss was NaN
        encoder.load_state_dict(best_state)
    encoder.eval()
    return Pretrained(encoder, history, best_epoch, any(r["collapsed"] for r in history))


def train_supervised(
    encoder: Encoder, train: Cases, val: Cases, scaler: Scaler, tasks, score, seed: int, lr: float,
    max_epochs: int = 50, patience: int = 10, batch_size: int = 256, min_steps: int = 10,
    weight_decay: float = 1e-4,
):
    """Train encoder and head end to end on the usable prefixes of labelled cases.

    One output layer per task on one shared encoder. The loss of a task is averaged over its
    prefixes (binary or multinomial cross-entropy, or squared error on standardised
    log(1 + days)) and tasks are weighted by their number of prefixes.
    ``train`` and ``val`` hold only the labelled cases that the label fraction allows.
    ``score(cases, predictions)`` on ``val`` decides early stopping. An epoch has at least
    ``min_steps`` update steps: with 15 labelled cases one pass is a single step, and 50 such
    steps would leave this comparator undertrained. Returns ``(predict, history)``.
    """
    heads = nn.ModuleList(nn.Linear(encoder.width, t.n_classes if t.kind == "multiclass" else 1) for t in tasks)
    scale = []
    for t, task in enumerate(tasks):
        days = train.target[..., t][train.usable[..., t]]
        log_days = np.log1p(days) if task.kind == "regression" else np.zeros(1)
        scale.append((float(log_days.mean()), float(max(log_days.std(), 1e-6))))
    optimiser = torch.optim.AdamW([*encoder.parameters(), *heads.parameters()], lr=lr, weight_decay=weight_decay)
    order = np.random.default_rng(seed)

    def predict(cases: Cases) -> np.ndarray:
        out = np.empty(cases.usable.shape)
        with torch.no_grad():
            z = torch.from_numpy(embed_cases(encoder, cases, scaler))
            for t, (task, head) in enumerate(zip(tasks, heads)):
                if task.kind == "multiclass":
                    out[..., t] = head(z).argmax(dim=-1).numpy()
                elif task.kind == "binary":
                    out[..., t] = torch.sigmoid(head(z))[..., 0].numpy()
                else:
                    log_days = head(z)[..., 0].numpy() * scale[t][1] + scale[t][0]
                    out[..., t] = np.expm1(np.clip(log_days, 0, 20))
        return out

    def task_losses(z, target, usable):
        """Summed loss and number of prefixes, per task."""
        for t, (task, head) in enumerate(zip(tasks, heads)):
            keep = usable[..., t]
            out, y = head(z[keep]), target[..., t][keep]
            if task.kind == "multiclass":
                yield F.cross_entropy(out, y.long(), reduction="sum"), len(y)
            elif task.kind == "binary":
                yield F.binary_cross_entropy_with_logits(out[:, 0], y, reduction="sum"), len(y)
            else:
                goal = (torch.log1p(y) - scale[t][0]) / scale[t][1]
                yield F.mse_loss(out[:, 0], goal, reduction="sum"), len(y)

    history, best, best_state, best_epoch = [], -np.inf, None, -1
    for epoch in range(max_epochs):
        encoder.train()
        total, steps = 0.0, 0
        while steps < min_steps or steps * batch_size < len(train):
            for idx in batches(len(train), batch_size, order):
                c = train.take(idx)
                batch = make_batch(c.activity, c.resource, c.elapsed, c.length, scaler)
                z = encoder(batch)
                usable, target = (torch.from_numpy(a[:, : z.shape[1]]) for a in (c.usable, c.target))
                sums, counts = zip(*task_losses(z, target, usable))
                loss = sum(sums) / sum(counts)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total, steps = total + loss.item(), steps + 1
        value = score(val, predict(val))
        history.append({"epoch": epoch, "train_loss": total / steps, "val_score": value})
        if best_state is None or value > best:
            best, best_epoch = value, epoch
            best_state = copy.deepcopy((encoder.state_dict(), heads.state_dict()))
        elif epoch - best_epoch >= patience:
            break
    encoder.load_state_dict(best_state[0])
    heads.load_state_dict(best_state[1])
    return predict, history


def new_encoder(cfg: dict, seed: int, n_activities: int, n_resources: int, max_len: int, vectors=None) -> Encoder:
    """Freshly seeded encoder: for one seed and architecture every arm starts from equal weights."""
    seed_everything(seed)
    return Encoder(
        n_activities, n_resources, cfg["width"], cfg["depth"], cfg.get("heads", 4), cfg["dropout"], max_len,
        activity_vectors=None if vectors is None else torch.as_tensor(vectors), use_resource=vectors is None,
    )
