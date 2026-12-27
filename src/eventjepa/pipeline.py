"""Configuration to result rows: the whole experiment for a list of seeds."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import baselines
from .data import Featurizer, load_xes, make_synthetic_log, outcomes, prefix_log, temporal_split
from .model import Encoder
from .probe import linear_probe
from .train import embed, pretrain, resolve_device, seed_everything

ROW_FIELDS = (
    "config_hash", "git_commit", "seed", "dataset", "method", "setting", "metric", "value",
    "timestamp", "wall_seconds", "device", "collapsed",
)
METHODS = ("majority", "random_encoder_probe", "supervised_transformer", "gradient_boosting", "jepa_probe")
SHUFFLED = "jepa_probe_shuffled_labels"


def config_hash(cfg: dict) -> str:
    """SHA-256 of the configuration dumped as YAML with sorted keys."""
    return hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()


def git_commit(root: Path) -> str:
    """HEAD, with ``-dirty`` for any uncommitted or untracked file, or ``nogit``."""

    def git(*args):
        # no optional locks: a plain `git status` may rewrite the index
        return subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "--verify", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit"


def setting_name(prefix_length: int, fraction: float) -> str:
    return f"prefix={prefix_length},labels={fraction:g}"


def load_dataset(cfg: dict) -> pd.DataFrame:
    params = dict(cfg)
    params.pop("name")
    kind = params.pop("kind")
    if kind == "synthetic":
        return make_synthetic_log(**params)
    if kind == "xes":
        return load_xes(**params)
    raise ValueError(f"unknown dataset kind {kind!r}")


def shuffled_probe(z, y, fraction, seed, n_repeats) -> dict[str, float]:
    """Mean probe metrics over label permutations.

    Labels are permuted within train, validation and test, so the true AUC is 0.5.
    Averaging over permutations keeps test-set sampling noise from hiding a leak.
    """
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_repeats):
        splits = [(zi, rng.permutation(yi)) for zi, yi in zip(z, y)]
        runs.append(linear_probe(*splits, fraction, seed))
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def run_seed(cfg: dict, log: pd.DataFrame, seed: int, device: str) -> tuple[list[dict], list[dict]]:
    """Run every method for one seed. Returns (partial result rows, per-epoch records)."""
    split = temporal_split(log, **cfg["split"])
    featurizer = Featurizer(split.train)
    sizes = (len(featurizer.activities), len(featurizer.resources))

    def new_encoder():
        # Reseeding makes each method independent of the others, and gives the random,
        # supervised and JEPA encoders the same initial weights.
        seed_everything(seed)
        return Encoder(*sizes, **cfg["model"])

    start = time.perf_counter()
    pre = pretrain(new_encoder(), featurizer.encode(split.train), seed, device, **cfg["pretrain"])
    pretrain_seconds = time.perf_counter() - start
    random_encoder = new_encoder().to(device).eval()

    rows = []

    def add(method, setting, scores, seconds, collapsed=None):
        for metric, value in scores.items():
            rows.append(
                {
                    "seed": seed, "method": method, "setting": setting, "metric": metric,
                    "value": value, "wall_seconds": seconds, "collapsed": collapsed,
                }
            )

    def timed(f, *args, **kwargs):
        t = time.perf_counter()
        return f(*args, **kwargs), time.perf_counter() - t

    for k in cfg["eval"]["prefix_lengths"]:
        parts = [featurizer.encode(prefix_log(s, k)) for s in (split.train, split.val, split.test)]
        y = [outcomes(p) for p in parts]

        def embeddings(encoder):
            return [embed(encoder, p, device).numpy() for p in parts]

        z_random, z_jepa = embeddings(random_encoder), embeddings(pre.encoder)
        for fraction in cfg["eval"]["label_fractions"]:
            name = setting_name(k, fraction)
            add("majority", name, *timed(baselines.majority, y[0], y[2], fraction, seed))
            add("random_encoder_probe", name, *timed(linear_probe, *zip(z_random, y), fraction, seed))
            scores, seconds = timed(
                baselines.supervised_transformer,
                new_encoder(), *parts, fraction, seed, device, **cfg["supervised"],
            )
            add("supervised_transformer", name, scores, seconds)
            add(
                "gradient_boosting", name,
                *timed(baselines.gradient_boosting, *parts, fraction, seed, *sizes),
            )
            scores, seconds = timed(linear_probe, *zip(z_jepa, y), fraction, seed)
            add("jepa_probe", name, scores, pretrain_seconds + seconds, pre.collapsed)
            scores, seconds = timed(
                shuffled_probe, z_jepa, y, fraction, seed, cfg["eval"]["n_shuffles"]
            )
            add(SHUFFLED, name, scores, pretrain_seconds + seconds, pre.collapsed)
    return rows, [{"seed": seed, **r} for r in pre.history]


def append_jsonl(path: Path, records: list[dict]) -> None:
    """Append records as strict JSON; NaN becomes null."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in records:
            clean = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in r.items()}
            f.write(json.dumps(clean, allow_nan=False) + "\n")


def run(cfg: dict, root: Path) -> list[dict]:
    """Run all seeds. Rows go to ``results_path`` and epochs to ``runs/<name>/train_log.jsonl``.

    Both files are appended to, once a seed has finished.
    """
    results_path = (root / cfg["results_path"]).resolve()
    if cfg["dataset"]["kind"] == "synthetic" and results_path.is_relative_to((root / "results").resolve()):
        raise ValueError("results/ is reserved for real data")
    torch.set_num_threads(cfg["num_threads"])
    device = resolve_device(cfg["device"])
    shared = {
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(root),
        "dataset": cfg["dataset"]["name"],
        "device": device,
    }
    log = load_dataset(cfg["dataset"])
    all_rows = []
    for seed in cfg["seeds"]:
        partial, epochs = run_seed(cfg, log, seed, device)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = [{f: {**shared, **p, "timestamp": now}[f] for f in ROW_FIELDS} for p in partial]
        append_jsonl(root / "runs" / cfg["name"] / "train_log.jsonl",
                     [{"config_hash": shared["config_hash"], **e} for e in epochs])
        append_jsonl(results_path, rows)
        all_rows += rows
    return all_rows
