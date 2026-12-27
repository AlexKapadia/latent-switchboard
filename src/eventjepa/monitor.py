"""Failure monitoring on agent traces (H5): scores from the first k steps of a run.

A run becomes a sequence of (agent id, action-type id, frozen text embedding). Those three
step fields are the only things a model sees; identifiers and labels stay on ``Run`` and are
used for splitting and evaluation. Scores are oriented so that higher means "more likely to
fail". Development code may read training and validation rooms only; see ``load_runs``.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn

from .objectives import (
    covariance_penalty,
    ema_update,
    embedding_std,
    is_collapsed,
    participation_ratio,
    prediction_loss,
    variance_penalty,
)
from .traces import MODEL_INPUT_FIELDS

MAX_K = 4  # step 5 of a one-puzzle room states the outcome
KINDS = ("jepa", "jepa_frozen_predictor", "jepa_shuffled_target", "next_embedding")
DEV_PARTS, TEST_PART = ("train", "val"), "test"

ROOT = Path(__file__).resolve().parents[2]
FINAL_DIR = ROOT / "configs" / "final"
ACCESS_LOG = ROOT / "results" / "TEST_ACCESS.md"


@dataclass(frozen=True)
class Schema:
    """What a model may read of a step. Set per dataset in the configuration file."""

    agents: tuple[str, ...]
    action_types: tuple[str, ...]
    agent_field: str = "agent"
    action_field: str = "action_type"
    text_field: str = "content"
    link_note: str | None = None  # key in ``notes`` whose shared values link task groups

    def __post_init__(self):
        if bad := set(self.fields) - set(MODEL_INPUT_FIELDS):
            raise ValueError(f"not model inputs: {sorted(bad)}")

    @property
    def fields(self) -> tuple[str, str, str]:
        return self.agent_field, self.action_field, self.text_field


# --- data and the guard on the test split -------------------------------------------------------


class TestSplitError(RuntimeError):
    """Raised when development code asks for a test room."""

    __test__ = False  # not a pytest class


@dataclass
class Run:
    run_id: str
    task_id: str
    room: str
    success: bool
    worker_model: str
    timed_out: bool  # any model call of the whole run returned nothing usable
    problems: frozenset[str]  # clue problems, used to link rooms and for nothing else
    steps: list[dict] = field(default_factory=list)

    @property
    def domain(self) -> str:
        return domain_of(self.room)


def domain_of(room: str) -> str:
    """Second part of ``dataset/domain/room``; "all" for datasets whose groups have no domain."""
    parts = room.split("/")
    return parts[1] if len(parts) > 2 else "all"


ROOM_PATTERN = re.compile(r'"task_group": "([^"]*)"')  # precedes every free-text field


def _records(path: Path, rooms: set[str]):
    """Parse only the lines of the wanted rooms; other lines are skipped unparsed."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ROOM_PATTERN.search(line).group(1) in rooms:
                record = json.loads(line)
                assert record["task_group"] in rooms
                yield record


def load_runs(
    split_file: Path,
    data_dir: Path,
    schema: Schema,
    rooms: list[str] | None = None,
    confirmatory: bool = False,
    final_config: Path | None = None,
    purpose: str = "",
    final_dir: Path = FINAL_DIR,
    access_log: Path = ACCESS_LOG,
) -> list[Run]:
    """Runs of ``rooms`` with their steps; by default every development room.

    A test room is refused unless ``confirmatory=True`` and ``final_config`` is a file under
    ``configs/final/``. Such a call reads the whole test split by default and appends a line to
    the access log before any data is read.
    """
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    development = {room for part in DEV_PARTS for room in split[part]}
    test = set(split[TEST_PART])
    if development & test:
        raise ValueError("the split file lists a room on two sides")
    wanted = set(rooms) if rooms is not None else (test if confirmatory else development)
    if unknown := wanted - development - test:
        raise ValueError(f"rooms not in the split file: {sorted(unknown)[:3]}")
    if wanted & test:
        if not confirmatory:
            raise TestSplitError(f"{len(wanted & test)} test rooms requested in development")
        if final_config is None:
            raise TestSplitError("the confirmatory path needs a configuration under configs/final/")
        final_config = Path(final_config).resolve()
        if not final_config.is_file() or not final_config.is_relative_to(Path(final_dir).resolve()):
            raise TestSplitError(f"{final_config} is not a file under {final_dir}")
        with open(access_log, "a", encoding="utf-8") as f:
            f.write(
                f"| {datetime.now(timezone.utc):%Y-%m-%d} | `eventjepa.monitor.load_runs`, "
                f"`{final_config.name}` | {len(wanted & test)} test rooms of `{Path(split_file).name}` "
                f"(steps and outcomes) | {purpose or 'confirmatory run'} | Yes |\n"
            )
    runs = {}
    for r in _records(Path(data_dir) / "runs.jsonl", wanted):
        runs[r["run_id"]] = Run(
            r["run_id"], r["task_id"], r["task_group"], bool(r["success"]), r["worker_model"], False,
            frozenset(json.loads(r["notes"])[schema.link_note] if schema.link_note else ()),
        )
    for s in _records(Path(data_dir) / "steps.jsonl", wanted):
        run = runs[s["run_id"]]
        assert s["step_index"] == len(run.steps)
        run.steps.append({name: s[name] for name in schema.fields})
        run.timed_out |= s["action_type"] == "message" and s["status"] == "error"
    return list(runs.values())


def linked_rooms(runs: list[Run]) -> list[list[str]]:
    """Sets of rooms connected by shared clue problems."""
    by_problem, rooms = defaultdict(set), defaultdict(set)
    for r in runs:
        rooms[r.room] |= r.problems
        for p in r.problems:
            by_problem[p].add(r.room)
    seen, sets = set(), []
    for start in sorted(rooms):
        if start in seen:
            continue
        stack, members = [start], set()
        while stack:
            room = stack.pop()
            if room not in members:
                members.add(room)
                stack += [n for p in rooms[room] for n in by_problem[p]]
        seen |= members
        sets.append(sorted(members))
    return sets


def grouped_folds(sets: list[list[str]], n_folds: int, seed: int) -> list[list[str]]:
    """Deal linked sets to folds, balancing rooms per clue domain. Reads no outcome."""
    order = list(sets)
    random.Random(seed).shuffle(order)
    order.sort(key=len, reverse=True)
    folds = [[] for _ in range(n_folds)]
    for rooms in order:
        domain = domain_of(rooms[0])
        size = [(sum(domain_of(r) == domain for r in f), len(f), i) for i, f in enumerate(folds)]
        folds[min(size)[2]] += rooms
    return [sorted(f) for f in folds]


def inner_split(sets: list[list[str]], train_rooms: set[str], share: float, seed: int) -> set[str]:
    """Rooms taken from the training rooms for early stopping, per clue domain, in linked sets."""
    held = set()
    order = [s for s in sets if set(s) <= train_rooms]
    random.Random(seed).shuffle(order)
    for domain in sorted({domain_of(r) for r in train_rooms}):
        quota = share * sum(domain_of(r) == domain for r in train_rooms)
        taken = 0
        for rooms in order:
            if domain_of(rooms[0]) == domain and taken + len(rooms) <= round(quota):
                held |= set(rooms)
                taken += len(rooms)
    return held


# --- features -----------------------------------------------------------------------------------


def content_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class Features:
    """Padded model inputs. ``text`` is scaled so that a unit vector has mean square one."""

    agent: torch.Tensor  # (runs, steps), 0 is padding
    action: torch.Tensor
    text: torch.Tensor  # (runs, steps, dim)
    lengths: torch.Tensor
    n_agents: int
    n_actions: int

    def __len__(self) -> int:
        return len(self.lengths)

    def take(self, idx) -> "Features":
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        n = int(self.lengths[idx].max())
        return Features(self.agent[idx, :n], self.action[idx, :n], self.text[idx, :n], self.lengths[idx],
                        self.n_agents, self.n_actions)

    def first(self, k: int) -> "Features":
        return Features(self.agent[:, :k], self.action[:, :k], self.text[:, :k], self.lengths.clamp(max=k),
                        self.n_agents, self.n_actions)

    def mask(self) -> torch.Tensor:
        return torch.arange(self.agent.shape[1]) < self.lengths[:, None]


def build_features(step_lists: list[list[dict]], vectors: dict[str, np.ndarray], schema: Schema) -> Features:
    """Read ``schema.fields`` of each step and nothing else. ``vectors`` maps the content hash
    to its frozen text embedding."""
    n, longest = len(step_lists), max(map(len, step_lists))
    dim = len(next(iter(vectors.values())))
    agent, action = np.zeros((n, longest), np.int64), np.zeros((n, longest), np.int64)
    text = np.zeros((n, longest, dim), np.float32)
    for i, steps in enumerate(step_lists):
        for t, s in enumerate(steps):
            agent[i, t] = 1 + schema.agents.index(s[schema.agent_field])
            action[i, t] = 1 + schema.action_types.index(s[schema.action_field])
            text[i, t] = vectors[content_key(s[schema.text_field])]
    lengths = torch.tensor([len(s) for s in step_lists])
    return Features(torch.from_numpy(agent), torch.from_numpy(action),
                    torch.from_numpy(text) * dim**0.5, lengths, len(schema.agents), len(schema.action_types))


# --- model --------------------------------------------------------------------------------------


class StepEncoder(nn.Module):
    """Causal transformer over steps; same block layout as ``eventjepa.model.Encoder``, which
    has no text input. Right padding never reaches a real position."""

    def __init__(self, n_agents: int, n_actions: int, text_dim: int, width: int, depth: int, heads: int,
                 dropout: float, max_len: int = 32):
        super().__init__()
        self.agent = nn.Embedding(n_agents + 1, width, padding_idx=0)
        self.action = nn.Embedding(n_actions + 1, width, padding_idx=0)
        self.text = nn.Linear(text_dim, width)
        self.position = nn.Embedding(max_len, width)
        nn.init.normal_(self.position.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, f: Features) -> torch.Tensor:
        n = f.agent.shape[1]
        x = self.agent(f.agent) + self.action(f.action) + self.text(f.text) + self.position(torch.arange(n))
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        return self.norm(self.blocks(x, mask=causal))


class NextStatePredictor(nn.Module):
    """g(z_t, a_{t+1}), with a_{t+1} the agent that acts next."""

    def __init__(self, n_agents: int, width: int, out_dim: int, hidden: int):
        super().__init__()
        self.next_agent = nn.Embedding(n_agents + 1, width, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, state: torch.Tensor, next_agent: torch.Tensor) -> torch.Tensor:
        return self.net(state + self.next_agent(next_agent))


class Monitor(nn.Module):
    """World model of successful runs. ``next_embedding`` regresses the frozen text embedding of
    the next step; every other kind predicts the state of an EMA target encoder."""

    def __init__(self, kind: str, n_agents: int, n_actions: int, text_dim: int, width: int, depth: int, heads: int, dropout: float,
                 predictor_hidden: int, max_steps: int = 32):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        self.kind = kind
        self.encoder = StepEncoder(n_agents, n_actions, text_dim, width, depth, heads, dropout, max_steps)
        out = text_dim if kind == "next_embedding" else width
        self.predictor = NextStatePredictor(n_agents, width, out, predictor_hidden)
        if kind == "jepa_frozen_predictor":
            self.predictor.requires_grad_(False)
        self.target = None
        if kind != "next_embedding":
            self.target = copy.deepcopy(self.encoder).requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.target is not None:
            self.target.eval()
        return self

    def transitions(self, f: Features):
        """States, predictions and targets for t -> t + 1, and the mask of real transitions."""
        z = self.encoder(f)
        if self.target is None:
            target = f.text
        else:
            with torch.no_grad():
                target = self.target(f)
        return z, self.predictor(z[:, :-1], f.agent[:, 1:]), target[:, 1:], f.mask()[:, 1:]

    @torch.no_grad()
    def errors(self, f: Features) -> np.ndarray:
        """Squared error per transition inside the first ``MAX_K`` steps, mean over dimensions;
        NaN where the run has no such transition."""
        self.eval()
        f = f.first(MAX_K)
        _, pred, target, mask = self.transitions(f)
        error = ((pred - target) ** 2).mean(-1).double()
        error[~mask] = float("nan")
        out = np.full((len(f), MAX_K - 1), np.nan)
        out[:, : error.shape[1]] = error.numpy()
        return out


SCORES = ("mse", "standardised", "cosine", "last", "maximum")


@torch.no_grad()
def score_definitions(monitor: Monitor, successful: Features, f: Features, k: int) -> dict[str, np.ndarray]:
    """Scores of the first k steps under each definition; NaN for a run without a transition.

    ``standardised`` subtracts the mean residual of the successful training runs per dimension and
    divides by its standard deviation before squaring. ``cosine`` is one minus the cosine of
    prediction and target. ``last`` and ``maximum`` are taken over the mean squared errors of the
    transitions, which ``mse`` averages.
    """
    if not 2 <= k <= MAX_K:
        raise ValueError(f"k must be between 2 and {MAX_K}")
    monitor.eval()

    def parts(features):
        _, pred, target, mask = monitor.transitions(features.first(k))
        return pred, target, mask

    pred, target, mask = parts(successful)
    normal = (pred - target)[mask]
    pred, target, mask = parts(f)
    residual = pred - target
    values = {
        "mse": (residual**2).mean(-1),
        "standardised": (((residual - normal.mean(0)) / normal.std(0)) ** 2).mean(-1),
        "cosine": 1 - nn.functional.cosine_similarity(pred, target, dim=-1),
    }
    empty, count = ~mask.any(1), mask.sum(1).clamp(min=1)
    out = {name: (v.double() * mask).sum(1) / count for name, v in values.items()}
    out["last"] = values["mse"].double()[torch.arange(len(f)), count - 1]
    out["maximum"] = values["mse"].double().masked_fill(~mask, -torch.inf).amax(1)
    return {name: np.where(empty, np.nan, v.numpy()) for name, v in out.items()}


def prefix_mean(errors: np.ndarray, k: int) -> np.ndarray:
    """Mean error over the transitions inside the first k steps; NaN if there is none."""
    if not 2 <= k <= MAX_K:
        raise ValueError(f"k must be between 2 and {MAX_K}")
    part = errors[:, : k - 1]
    count = (~np.isnan(part)).sum(1)
    return np.where(count > 0, np.nansum(part, 1) / np.maximum(count, 1), np.nan)


def fill_missing(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """A run that ended before its first transition gets the mean score of the successful training
    runs: no evidence either way. Result rows must hold a number for every run."""
    return np.where(np.isnan(scores), np.nanmean(reference), scores)


def fit_monitor(kind: str, train: Features, held_out: Features, model: dict, training: dict, seed: int,
                on_epoch=None):
    """Train on successful runs and keep the epoch with the best held-out criterion.

    ``model`` has width, depth, dropout, lr, tau and weights (prediction, variance, covariance).
    Returns the monitor and one record per epoch. ``stop_on`` is ``prediction`` (held-out
    prediction loss) or ``normalised`` (that loss divided by the variance of its targets).
    ``on_epoch(monitor, record)`` is called after every epoch, with the monitor in eval mode.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, held_out = train.first(training["max_steps"]), held_out.first(training["max_steps"])
    monitor = Monitor(kind, train.n_agents, train.n_actions, train.text.shape[-1], model["width"],
                      model["depth"], training["heads"], model["dropout"], training["predictor_hidden"],
                      training["max_steps"])
    w_pred, w_var, w_cov = model["weights"]
    params = [p for p in monitor.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=model["lr"], weight_decay=training["weight_decay"])
    usable = np.flatnonzero(train.lengths.numpy() > 1)
    best, best_state, history = np.inf, None, []
    for epoch in range(training["epochs"]):
        monitor.train()
        order = rng.permutation(usable)
        total = 0.0
        for i in range(0, len(order), training["batch_size"]):
            batch = train.take(order[i : i + training["batch_size"]])
            z, pred, target, mask = monitor.transitions(batch)
            pred, target = pred[mask], target[mask]
            if kind == "jepa_shuffled_target":
                target = target[torch.randperm(len(target))]
            loss = prediction_loss(pred, target)
            total += loss.item() * len(batch)
            if kind != "next_embedding":
                states = z[batch.mask()]
                loss = w_pred * loss + w_var * variance_penalty(states) + w_cov * covariance_penalty(states)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            if monitor.target is not None:
                ema_update(monitor.target, monitor.encoder, model["tau"])
        monitor.eval()
        with torch.no_grad():
            _, pred, target, mask = monitor.transitions(held_out)
            pred, target = pred[mask], target[mask]
            if kind == "jepa_shuffled_target":
                target = target[torch.randperm(len(target), generator=torch.Generator().manual_seed(0))]
            held = float(((pred - target) ** 2).mean())
            normalised = held / float(target.var(dim=0).mean())
            states = monitor.encoder(train)[train.mask()]
            std = float(embedding_std(states).mean())
            record = {
                "epoch": epoch, "train_prediction": total / len(order), "held_prediction": held,
                "held_normalised": normalised, "embedding_std_mean": std,
                "embedding_std_min": float(embedding_std(states).min()),
                "participation_ratio": participation_ratio(states),
                "collapsed": bool(is_collapsed(std, training["collapse_threshold"])),
            }
        history.append(record)
        if on_epoch is not None:
            on_epoch(monitor, record)
        value = held if training["stop_on"] == "prediction" else normalised
        if value < best:
            best, best_epoch, best_state = value, epoch, copy.deepcopy(monitor.state_dict())
        elif epoch - best_epoch >= training["patience"]:
            break
    if best_state is None:
        raise RuntimeError("the held-out loss was never finite")
    monitor.load_state_dict(best_state)
    monitor.eval()
    for record in history:
        record["selected"] = record["epoch"] == best_epoch
    return monitor, history


def scramble(f: Features, k: int, rng: np.random.Generator) -> Features:
    """The first k steps of every run in a random order that differs from the original."""
    out = f.first(k)
    index = np.tile(np.arange(out.agent.shape[1]), (len(f), 1))
    for i, n in enumerate(out.lengths.tolist()):
        if n > 1:
            order = rng.permutation(n)
            while (order == np.arange(n)).all():
                order = rng.permutation(n)
            index[i, :n] = order
    rows, index = torch.arange(len(f))[:, None], torch.from_numpy(index)
    return Features(out.agent[rows, index], out.action[rows, index], out.text[rows, index], out.lengths,
                    out.n_agents, out.n_actions)


# --- baselines on the same prefix -----------------------------------------------------------------


def mean_text(f: Features, k: int) -> np.ndarray:
    f = f.first(k)
    mask = f.mask()[..., None]
    return ((f.text * mask).sum(1) / f.lengths[:, None]).double().numpy()


def markov_surprise(train: Features, f: Features, k: int) -> np.ndarray:
    """Mean of -log p(next agent | agent) over the prefix; add-one counts from ``train``. NaN for a
    run without a transition."""
    counts = np.ones((train.n_agents, train.n_agents))
    a, mask = train.agent.numpy() - 1, train.mask()[:, 1:].numpy()
    np.add.at(counts, (a[:, :-1][mask], a[:, 1:][mask]), 1)
    surprise = -np.log(counts / counts.sum(1, keepdims=True))
    f = f.first(k)
    b, mask = np.maximum(f.agent.numpy() - 1, 0), f.mask()[:, 1:].numpy()
    values = np.where(mask, surprise[b[:, :-1], b[:, 1:]], np.nan)
    return prefix_mean(np.pad(values, ((0, 0), (0, MAX_K - 1 - values.shape[1])), constant_values=np.nan), k)


def mahalanobis(train: Features, f: Features, k: int) -> np.ndarray:
    """Distance of the prefix's mean text embedding, with Ledoit-Wolf shrinkage."""
    return np.sqrt(LedoitWolf().fit(mean_text(train, k)).mahalanobis(mean_text(f, k)))


def text_length(step_lists: list[list[dict]], k: int, field: str = "content") -> np.ndarray:
    return np.array([sum(len(s[field]) for s in steps[:k]) for steps in step_lists], float)


def supervised_probe(train: Features, failed: np.ndarray, inner: np.ndarray, f: Features, k: int, grid):
    """Probability of failure. C is the one with the lowest log loss on the ``inner`` runs. Inputs are
    on the scale of the unit-length text embeddings."""
    scale = train.text.shape[-1] ** -0.5
    x = scale * mean_text(train, k)

    def fit(rows, c):
        return LogisticRegression(C=c, max_iter=5000).fit(x[rows], failed[rows])

    losses = [log_loss(failed[inner], fit(~inner, c).predict_proba(x[inner])[:, 1], labels=[0, 1]) for c in grid]
    c = grid[int(np.argmin(losses))]
    return fit(np.ones(len(x), bool), c).predict_proba(scale * mean_text(f, k))[:, 1], c


# --- test statistic -------------------------------------------------------------------------------


@dataclass
class PairTable:
    """Per task with mixed outcomes: pairs (failed, successful) and pairs won by the failed run."""

    tasks: list[str]
    wins: np.ndarray
    pairs: np.ndarray

    @property
    def auroc(self) -> float:
        return float(self.wins.sum() / self.pairs.sum()) if len(self.tasks) else float("nan")


def pair_table(scores, failed, tasks) -> PairTable:
    """Ties, and pairs in which a run has no score, count one half."""
    groups = defaultdict(lambda: ([], []))
    for s, y, t in zip(scores, failed, tasks, strict=True):
        groups[t][int(y)].append(s)
    names, wins, pairs = [], [], []
    for t in sorted(groups):
        good, bad = (np.asarray(g, float) for g in groups[t])
        if len(good) and len(bad):
            higher, lower = bad[:, None] > good, bad[:, None] < good
            names.append(t)
            wins.append(higher.sum() + 0.5 * (~higher & ~lower).sum())
            pairs.append(len(good) * len(bad))
    return PairTable(names, np.array(wins, float), np.array(pairs, float))


def within_task_auroc(scores, failed, tasks) -> float:
    return pair_table(scores, failed, tasks).auroc


def average_tables(tables: list[PairTable]) -> PairTable:
    """Same pairs scored by several seeds: mean wins per task."""
    assert all(t.tasks == tables[0].tasks for t in tables)
    return PairTable(tables[0].tasks, np.mean([t.wins for t in tables], axis=0), tables[0].pairs)


def bootstrap(table: PairTable, resamples: int, seed: int, minus: PairTable | None = None,
              cluster=lambda task: task) -> tuple[float, float]:
    """95% percentile interval of the AUROC, or of its difference to ``minus`` on the same
    resamples. ``cluster`` maps a task to the unit that is resampled."""
    if not table.tasks:
        return float("nan"), float("nan")
    wins = table.wins if minus is None else table.wins - minus.wins
    if minus is not None:
        assert minus.tasks == table.tasks
    names = [cluster(t) for t in table.tasks]
    units = {u: i for i, u in enumerate(sorted(set(names)))}
    owner = np.array([units[u] for u in names])
    w, p = np.bincount(owner, wins), np.bincount(owner, table.pairs)
    draw = np.random.default_rng(seed).integers(0, len(units), (resamples, len(units)))
    low, high = np.quantile(w[draw].sum(1) / p[draw].sum(1), [0.025, 0.975])
    return float(low), float(high)


def pooled_auroc(scores, failed, folds) -> float:
    """AUROC over all pairs of runs of one fold, averaged over folds by number of runs. Scores of
    different folds come from different models and are not compared. Runs without a score are
    left out."""
    scores, failed, folds = np.asarray(scores, float), np.asarray(failed), np.asarray(folds)
    values, sizes = [], []
    for fold in np.unique(folds):
        keep = (folds == fold) & ~np.isnan(scores)
        if len(np.unique(failed[keep])) == 2:
            values.append(roc_auc_score(failed[keep], scores[keep]))
            sizes.append(keep.sum())
    return float(np.average(values, weights=sizes)) if values else float("nan")


# --- search ---------------------------------------------------------------------------------------


def draw_configs(space: dict, n: int, seed: int) -> list[dict]:
    """``n`` different configurations drawn at random from the full grid."""
    grid = [dict(zip(space, values, strict=True)) for values in itertools.product(*space.values())]
    return random.Random(seed).sample(grid, min(n, len(grid)))


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
