"""The event-log study (H3, H4): data for every arm, search, selection, seeds, test guard.

Development code only ever holds ``Study`` objects, which contain training and validation
cases. The single route to test cases is ``load_test_cases``, which calls ``authorise_test``.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import itertools
import json
import os
import pickle
import random
import time
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import realdata
from .baselines import aggregate_prefixes, constant, fit_boosting, last_activity_rate
from .data import Vocabulary
from .metrics import macro_f1, prefix_auc, prefix_mean
from .pipeline import ROW_FIELDS, append_jsonl, config_hash, git_commit
from .pretrain import (
    Cases, Scaler, Task, build_objective, embed_cases, new_encoder, pretrain, train_supervised,
)
from .probe import fit_probe, validation_fraction

MAX_PREFIX = 40
END = "<end of case>"
NEXT_ACTIVITY, REMAINING_TIME = "next_activity", "remaining_time"
LABEL_FRACTIONS = (0.01, 0.1, 1.0)
SEARCH_FRACTION = 0.1
SEARCH_SEED = 20261227
N_CONFIGS = 12
SEEDS = (0, 1, 2, 3, 4)

CLASSICAL = ("majority", "last_activity", "logreg_agg", "gbt_agg")
OBJECTIVE_OF = {  # arm -> pretraining objective
    "jepa_probe": "jepa",
    "masked_probe": "masked",
    "next_event_probe": "next_event",
    "byol_probe": "byol",
    "jepa_random_predictor": "jepa_random_predictor",
    "jepa_shuffled_target": "jepa_shuffled_target",
    "regulariser_only": "regulariser_only",
    "jepa_sigreg": "jepa_sigreg",
}
PRETRAINED = tuple(OBJECTIVE_OF)
METHODS = (*CLASSICAL, "random_encoder_probe", "supervised_scratch", *PRETRAINED)

# --------------------------------------------------------------------------------------
# Search space (PREREGISTRATION.md section 10)
# --------------------------------------------------------------------------------------

ENCODER_SPACE = {"width": (32, 64, 128), "depth": (2, 4), "dropout": (0.0, 0.1), "lr": (3e-4, 1e-3)}
JEPA_SPACE = {"tau": (0.99, 0.996), "horizons": ((1,), (1, 2, 3)), "weights": ((25, 25, 1), (1, 1, 0.04))}
OWN_SPACE = {
    **{m: JEPA_SPACE for m in ("jepa_probe", "jepa_random_predictor", "jepa_shuffled_target", "regulariser_only")},
    # SIGReg takes the place of the VICReg weights: the defaults of LeJEPA and LeWorldModel
    "jepa_sigreg": {**{k: JEPA_SPACE[k] for k in ("tau", "horizons")}, "sigreg_weight": (0.05, 0.1)},
    "masked_probe": {"mask_rate": (0.15, 0.3)},
    "next_event_probe": {},
    "byol_probe": {"tau": (0.99, 0.996), "augmentation": ("low", "high")},
    "supervised_scratch": {},
    "random_encoder_probe": {},
}


def sample_configs(method: str, n: int = N_CONFIGS, seed: int = SEARCH_SEED) -> list[dict]:
    """``n`` configurations. The encoder part is drawn first, without replacement and with the same
    seed for every method, so all methods search the same encoders. Methods with the same own
    space get identical configurations."""
    rng = random.Random(seed)
    grid = [dict(zip(ENCODER_SPACE, v)) for v in itertools.product(*ENCODER_SPACE.values())]
    configs = [{**c, "heads": 4} for c in rng.sample(grid, n)]
    for c in configs:
        for key, options in OWN_SPACE[method].items():
            value = rng.choice(options)
            c[key] = list(value) if isinstance(value, tuple) else value
    return configs


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


@dataclass
class Study:
    """Everything a development run may see of one log in one input variant."""

    name: str
    tasks: tuple[Task, ...]
    max_len: int  # L
    train: Cases
    val: Cases
    scaler: Scaler
    activities: Vocabulary
    resources: Vocabulary
    next_activities: Vocabulary  # classes of the next-activity task, with the end-of-case token
    vectors: np.ndarray | None = None  # frozen text vectors by activity id (H4 input), or None

    def only(self, names) -> "Study":
        """The same log with some of its tasks, all of one kind. Tasks that are run together share
        one labelled subset, which is stratified by outcome only if they are outcomes."""
        at = [i for i, t in enumerate(self.tasks) if t.name in names]
        tasks = tuple(self.tasks[i] for i in at)
        if len(tasks) != len(names) or len({t.kind for t in tasks}) != 1:
            raise ValueError(f"need known tasks of one kind, got {names}")

        def cut(c: Cases) -> Cases:
            strata = c.strata if tasks[0].kind == "binary" else np.full(len(c), "all", dtype=object)
            return replace(c, target=c.target[..., at], usable=c.usable[..., at], strata=strata)

        return replace(self, tasks=tasks, train=cut(self.train), val=cut(self.val))

    def names(self, group: str) -> list[str]:
        """``outcome`` stands for all binary tasks; any other group is a task name."""
        return [t.name for t in self.tasks if t.kind == "binary"] if group == "outcome" else [group]


def prefix_limit(cut: pd.Series) -> int:
    """L: the smaller of 40 and the 90th percentile of usable prefix length (training cases)."""
    return int(min(MAX_PREFIX, np.floor(np.quantile(cut, 0.9))))


def pad_cases(events, ids, strata, target, usable, pretrain_length, activities, resources, limit) -> Cases:
    """Arrays for the cases ``ids``. ``usable`` is (cases, limit, tasks); events of a case beyond
    both its last usable prefix and its pretraining length are not stored."""
    length = np.where(usable.any(axis=2), np.arange(1, limit + 1), 0).max(axis=1)
    stored = np.maximum(length, pretrain_length)
    row = pd.Series(np.arange(len(ids)), index=ids)
    e = events[events["case_id"].isin(row.index) & (events["k"] <= limit)]
    r, k = row[e["case_id"]].to_numpy(), e["k"].to_numpy()
    inside = k <= stored[r]
    e, r, k = e[inside], r[inside], k[inside] - 1
    start = events[events["k"] == 1].set_index("case_id")["timestamp"]
    seconds = (e["timestamp"] - e["case_id"].map(start)).dt.total_seconds().to_numpy()
    arrays = {}
    for name, values, dtype in (
        ("activity", activities.encode(e["activity"]), np.int64),
        ("resource", resources.encode(e["resource"]), np.int64),
        ("elapsed", seconds, np.float64),
    ):
        arrays[name] = np.zeros((len(ids), limit), dtype=dtype)
        arrays[name][r, k] = values
    return Cases(np.asarray(ids, dtype=object), **arrays, length=stored, pretrain_length=pretrain_length,
                 strata=np.asarray(strata, dtype=object), target=target.astype(np.float32), usable=usable)


def outcome_strata(y: np.ndarray) -> list[str]:
    return [" ".join(map(str, row)) for row in y]


def process_targets(events: pd.DataFrame, ids, limit: int, next_activities: Vocabulary) -> np.ndarray:
    """(cases, limit, 2): class id of the next activity (or the end token) and days until the last
    event of the case, for every prefix of the full traces ``events``; NaN past the case end."""
    row = pd.Series(np.arange(len(ids)), index=ids)
    case = events["case_id"]
    following = events.groupby("case_id")["activity"].shift(-1).fillna(END)
    days = (case.map(events.groupby("case_id")["timestamp"].max()) - events["timestamp"]).dt.total_seconds() / 86400
    keep = (events["k"] <= limit).to_numpy()
    out = np.full((len(ids), limit, 2), np.nan)
    at = row[case[keep]].to_numpy(), events["k"].to_numpy()[keep] - 1
    out[(*at, 0)] = next_activities.encode(following[keep])
    out[(*at, 1)] = days[keep]
    return out


def development_cases(log, part: str, limit: int, extra, activities=None, resources=None, next_activities=None):
    """Cases of ``train`` or ``val``. Pretraining sees a labelled case only up to the first event
    that reveals its label for any task: full traces would show the outcome of cases whose
    labels a small label fraction is meant to hide. Cases without any label are used whole.

    Tasks are the outcomes of the log, then ``extra`` (next activity, remaining time). The extra
    tasks are scored on the prefixes that pretraining may see. For a log without outcomes these
    are all prefixes of the full traces."""
    events = log.case_events(part)  # refuses the test part
    size = events.groupby("case_id").size()
    ids = size.index
    y, cut = log.y.loc[ids], log.cut.loc[ids].where(log.y.loc[ids].notna())
    pre = np.minimum(cut.min(axis=1).fillna(size), limit).to_numpy(dtype=np.int64)
    k = np.arange(1, limit + 1)[None, :, None]
    usable = k <= cut.fillna(0).to_numpy()[:, None, :]
    if next_activities is None:
        next_activities = Vocabulary([*events["activity"], END])
    process = process_targets(events, ids, limit, next_activities)[..., [(NEXT_ACTIVITY, REMAINING_TIME).index(t) for t in extra]]
    outcome = np.broadcast_to(y.to_numpy(float)[:, None, :], usable.shape)
    seen_part = np.broadcast_to((np.arange(1, limit + 1) <= pre[:, None])[..., None], process.shape)
    target, usable = np.concatenate([outcome, process], axis=2), np.concatenate([usable, seen_part], axis=2)
    if activities is None:  # training vocabulary, from the events that are kept
        kept = np.maximum(pre, np.minimum(cut.max(axis=1).fillna(0), limit))
        seen = events[events["k"] <= events["case_id"].map(pd.Series(kept, index=ids))]
        activities, resources = Vocabulary(seen["activity"]), Vocabulary(seen["resource"])
    cases = pad_cases(events, ids, outcome_strata(y.to_numpy(float)), target, usable, pre, activities, resources, limit)
    return cases.take(cases.length > 0), activities, resources, next_activities


def make_study(log, extra=(NEXT_ACTIVITY, REMAINING_TIME), activities: Vocabulary | None = None, vectors=None) -> Study:
    """Training and validation parts of a prepared log. Nothing of the test part is kept.

    ``log`` needs ``name``, ``y``, ``cut``, ``split``, ``case_events`` and, for the confirmatory path,
    ``events`` and ``prefixes`` (see ``realdata.PreparedLog``). ``y`` may have no columns."""
    ids = log.split.ids("train")
    labelled = log.y.loc[ids].notna().any(axis=1)
    if labelled.any():
        limit = prefix_limit(log.cut.loc[ids][labelled].max(axis=1))
    else:
        limit = prefix_limit(log.case_events("train").groupby("case_id").size())
    train, own, resources, following = development_cases(log, "train", limit, extra)
    if activities is not None:
        train, *_ = development_cases(log, "train", limit, extra, activities, resources, following)
    activities = activities or own
    val, *_ = development_cases(log, "val", limit, extra, activities, resources, following)
    kinds = {NEXT_ACTIVITY: Task(NEXT_ACTIVITY, "multiclass", len(following)), REMAINING_TIME: Task(REMAINING_TIME, "regression")}
    tasks = (*(Task(t) for t in log.y.columns), *(kinds[t] for t in extra))
    return Study(log.name, tasks, limit, train, val, Scaler.fit(train), activities, resources, following, vectors)


def embed_names(names, cache: Path, model: str = "all-minilm", url: str = "http://127.0.0.1:11434") -> np.ndarray:
    """Text embeddings of activity names from the local Ollama server, cached on disk with the
    model tag and digest. Runs on the CPU and unloads the model at once: the server is shared."""
    names = sorted(names)
    if cache.exists():
        stored = json.loads(cache.read_text())
        if stored["names"] == names:
            return np.array(stored["vectors"], dtype=np.float32)

    def call(path, body=None):
        request = urllib.request.Request(
            url + path, data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "research-data-script/0.1"},
        )
        with urllib.request.urlopen(request, timeout=300) as reply:
            return json.loads(reply.read())

    tags = {m["name"]: m["digest"] for m in call("/api/tags")["models"]}
    tag = model if ":" in model else f"{model}:latest"
    vectors = call("/api/embed", {"model": tag, "input": names, "keep_alive": 0, "options": {"num_gpu": 0}})["embeddings"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"model": tag, "digest": tags[tag], "names": names, "vectors": vectors}))
    return np.array(vectors, dtype=np.float32)


def text_table(vocabulary: Vocabulary, vector_of: dict[str, np.ndarray]) -> np.ndarray:
    """One row per id; padding and unknown are zero. Unit vectors are scaled by sqrt(dimension) so
    that their entries have the size of the entries of a learned embedding."""
    width = len(next(iter(vector_of.values())))
    table = np.zeros((len(vocabulary), width), dtype=np.float32)
    for name, i in vocabulary.ids.items():
        table[i] = vector_of[name] * np.sqrt(width)
    return table


def load_log(entry: dict, name: str):
    """A prepared log from the ``loader`` ("module:function") of its entry in the configuration."""
    module, function = entry["loader"].split(":")
    return getattr(importlib.import_module(module), function)(name)


def prepare_studies(entries: dict[str, dict], root: Path, text_pair=None) -> None:
    """Write the ``Study`` pickles that all runs read, so that workers never open a full log.

    ``entries`` maps a log to its ``loader`` and ``extra_tasks``. ``text_pair`` names the logs that
    also get the H4 input."""
    folder = root / "runs/dev_eventlog/cache"
    folder.mkdir(parents=True, exist_ok=True)
    logs = {n: load_log(e, n) for n, e in entries.items()}
    ids = {n: make_study(log, entries[n]["extra_tasks"]) for n, log in logs.items()}
    for n, study in ids.items():
        (folder / f"{n}_ids.pkl").write_bytes(pickle.dumps(study))
    if text_pair:
        pair = tuple(text_pair)
        union = sorted({a for n in pair for a in ids[n].activities.ids})
        vectors = embed_names(union, root / "data/processed/embeddings/activity_names.json")
        shared = Vocabulary(union)
        table = text_table(shared, dict(zip(union, vectors)))
        for n in pair:
            (folder / f"{n}_text.pkl").write_bytes(pickle.dumps(make_study(logs[n], entries[n]["extra_tasks"], shared, table)))


@functools.lru_cache(maxsize=2)
def get_study(root: Path, name: str, variant: str) -> Study:
    return pickle.loads((root / f"runs/dev_eventlog/cache/{name}_{variant}.pkl").read_bytes())


# --------------------------------------------------------------------------------------
# Labels and scores
# --------------------------------------------------------------------------------------


def labelled_rows(cases: Cases, fraction: float, seed: int) -> np.ndarray:
    """Rows of the labelled subset: ``realdata.labelled_cases``, stratified by the combination of
    the case's outcome labels. One draw serves all tasks, so the budget of cases is spent once."""
    rows = np.flatnonzero(cases.usable.any(axis=(1, 2)))
    chosen = realdata.labelled_cases(pd.Series(cases.strata[rows], index=cases.ids[rows]), fraction, seed)
    return rows[np.isin(cases.ids[rows], chosen)]


def task_rows(cases: Cases, t: int):
    """(case, position) of every prefix scored for task ``t``, and its label."""
    i, k = np.nonzero(cases.usable[..., t])
    return i, k, cases.target[i, k, t]


def task_scores(task: Task, y, prediction, lengths) -> tuple[dict, dict, float]:
    """Metrics of one task, its main metric per prefix length, and a score to maximise."""
    if task.kind == "binary":
        value, table = prefix_auc(y, prediction, lengths)
        return {"weighted_prefix_auc": value}, table, value
    if task.kind == "multiclass":
        value, table = prefix_mean(y == prediction, lengths)
        return {"accuracy": value, "macro_f1": macro_f1(y, prediction)}, table, value
    value, table = prefix_mean(np.abs(y - prediction), lengths)
    return {"mae_days": value}, table, -value


def score_cases(cases: Cases, p: np.ndarray, tasks) -> dict:
    """Scores of predictions ``p`` (cases, L, tasks). ``score`` is the mean over the tasks for which
    it is defined (an AUC may not be); ``undefined`` counts the others."""
    per_task, tables, scores = {}, {}, []
    for t, task in enumerate(tasks):
        i, k, y = task_rows(cases, t)
        per_task[task.name], tables[task.name], score = task_scores(task, y, p[i, k, t], k + 1)
        scores.append(score)
    defined = [v for v in scores if not np.isnan(v)]
    return {
        "score": float(np.mean(defined)) if defined else float("nan"),
        "per_task": per_task, "per_prefix": tables, "undefined": len(scores) - len(defined),
    }


def rank_score(value: float) -> float:
    return -np.inf if np.isnan(value) else value


def fit_per_task(fit, x: np.ndarray, x_val, x_eval, train: Cases, val: Cases, evaluation: Cases, tasks):
    """Fit one model per task on prefix rows. ``train`` and ``val`` hold only allowed labelled cases.
    Regression models are fitted to log(1 + days) and their predictions turned back into days.
    Returns predictions for ``val`` and ``evaluation``, the choices made and the number of tasks for
    which the labelled cases have one value only."""
    out = [np.full(c.usable.shape, np.nan) for c in (val, evaluation)]
    choices, one_class = [], 0
    for t, task in enumerate(tasks):
        (i, k, y), (iv, kv, yv) = task_rows(train, t), task_rows(val, t)
        one_class += len(np.unique(y)) < 2
        days = task.kind == "regression"

        def back(values):
            return np.expm1(np.clip(values, 0, 20)) if days else values

        predict, choice = fit(
            x[i, k], np.log1p(y) if days else y.astype(int), x_val[iv, kv], np.log1p(yv) if days else yv.astype(int),
            lambda a, b: rank_score(task_scores(task, yv, back(b), kv + 1)[2]), kind=task.kind,
        )
        choices.append(choice)
        for target, c, features in zip(out, (val, evaluation), (x_val, x_eval)):
            ie, ke, _ = task_rows(c, t)
            target[ie, ke, t] = back(predict(features[ie, ke]))
    return out[0], out[1], choices, one_class


# --------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------


def make_encoder(study: Study, cfg: dict, seed: int):
    return new_encoder(cfg, seed, len(study.activities), len(study.resources), study.max_len, study.vectors)


def pretrained_encoder(root: Path, source: Study, variant: str, method: str, cfg: dict, seed: int, training: dict):
    """Train or reload a pretrained encoder. Returns it with a record of the run."""
    key = config_hash({"source": source.name, "input": variant, "method": method, "cfg": cfg, "seed": seed,
                       "training": training})[:20]
    path = root / f"runs/dev_eventlog/models/{key}.pt"
    encoder = make_encoder(source, cfg, seed)
    if path.exists():
        saved = torch.load(path, weights_only=True)
        encoder.load_state_dict(saved["state"])
        encoder.eval()
        return encoder, {**saved["record"], "reloaded": True}
    start = time.perf_counter()
    objective = build_objective(
        OBJECTIVE_OF[method], encoder, source.scaler, cfg, source.train, len(source.activities), len(source.resources)
    )
    val, limit = source.val, training.get("val_cases")
    if limit and limit < len(val):  # a fixed subset for the stopping loss and the diagnostics
        val = val.take(np.sort(np.random.default_rng(0).permutation(len(val))[:limit]))
    result = pretrain(
        objective, source.train, val, seed, cfg["lr"], training["max_epochs"], training["patience"],
        training["batch_size"], stop=training.get("stop", "loss"),
    )
    record = {
        "model": key, "void": result.void, "best_epoch": result.best_epoch, "epochs": len(result.history),
        "pretrain_seconds": time.perf_counter() - start, "at_best": result.history[max(result.best_epoch, 0)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"state": encoder.state_dict(), "record": record}, partial)
    partial.rename(path)
    tag = {"model": key, "source": source.name, "input": variant, "method": method, "seed": seed, "cfg": cfg}
    append_jsonl(root / "runs/dev_eventlog/train_log.jsonl", [{**tag, **h} for h in result.history])
    return encoder, record


def evaluate_method(
    root: Path, study: Study, source: Study, variant: str, method: str, cfg, seed: int, fraction: float,
    training: dict, evaluation: Cases, label_seed: int | None = None,
) -> dict:
    """Train one arm at one label fraction on the tasks of ``study`` and score it on ``evaluation``.
    ``seed`` sets initialisation and, unless ``label_seed`` is given, the labelled subset.

    ``source`` is the log used for pretraining and scaling: the study itself except in H4.
    ``selection`` is the metric on the validation cases whose labels the fraction allows.
    """
    start = time.perf_counter()
    draw = seed if label_seed is None else label_seed
    train = study.train.take(labelled_rows(study.train, fraction, draw))
    val = study.val.take(labelled_rows(study.val, validation_fraction(fraction), draw))
    record, one_class, choices = {}, 0, None
    parts = (train, val, evaluation)
    if method in PRETRAINED or method == "random_encoder_probe":
        if method in PRETRAINED:
            encoder, record = pretrained_encoder(root, source, variant, method, cfg, seed, training["pretrain"])
        else:
            encoder = make_encoder(source, cfg, seed).eval()
        z = [embed_cases(encoder, c, source.scaler) for c in parts]
        p_val, p, choices, one_class = fit_per_task(fit_probe, *z, *parts, study.tasks)
    elif method == "supervised_scratch":
        encoder = make_encoder(study, cfg, seed)
        predict, history = train_supervised(
            encoder, train, val, study.scaler, study.tasks,
            lambda c, q: rank_score(score_cases(c, q, study.tasks)["score"]), seed, cfg["lr"], **training["supervised"],
        )
        one_class = sum(len(np.unique(task_rows(train, t)[2])) < 2 for t in range(len(study.tasks)))
        p_val, p = predict(val), predict(evaluation)
        best = int(np.argmax([h["val_score"] for h in history]))
        record = {"epochs": len(history), "best_epoch": best}
    elif method in ("logreg_agg", "gbt_agg"):
        resources = study.vectors is None
        x = [
            aggregate_prefixes(c.activity, c.resource if resources else None, study.scaler(c.elapsed),
                               len(study.activities), len(study.resources))
            for c in parts
        ]
        fit = fit_probe if method == "logreg_agg" else functools.partial(fit_boosting, seed=seed)
        p_val, p, choices, one_class = fit_per_task(fit, *x, *parts, study.tasks)
    elif method in ("majority", "last_activity"):
        def fit(a, y, a_val, y_val, score, kind):
            if method == "majority":
                return (lambda q: np.full(len(q), constant(y, kind))), None
            return (lambda q: last_activity_rate(a, y, q, len(study.activities), kind)), None
        p_val, p, choices, one_class = fit_per_task(fit, *(c.activity for c in parts), *parts, study.tasks)
    else:
        raise ValueError(f"unknown method {method!r}")
    seconds = time.perf_counter() - start + (record["pretrain_seconds"] if record.get("reloaded") else 0.0)
    return {
        "predictions": p, "scores": score_cases(evaluation, p, study.tasks), "selection": score_cases(val, p_val, study.tasks),
        "one_class_tasks": one_class, "choices": choices, "record": record,
        "n_train_cases": len(train), "n_selection_cases": len(val),
        "wall_seconds": seconds,  # with pretraining, also when a saved encoder was reused
    }


def job_key(job: dict) -> str:
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:20]


def hypothesis_of(job: dict) -> str | None:
    """The hypothesis whose rule reads the job's outcome rows, or None (see reports/stats_notes.md).

    H4 compares the transferred encoder with training from scratch on the same input, so text-input
    encoders pretrained on the target log itself carry None: they have the same method names."""
    if job["stage"] == "search" or job["tasks"] != "outcome":
        return None
    if job["input"] == "ids":
        return "H3"
    return "H4" if job["source"] != job["log"] or job["method"] == "supervised_scratch" else None


def result_rows(job: dict, fraction: float, out: dict, commit: str, split: str) -> list[dict]:
    """One row per task and metric, readable by ``scripts/aggregate.py``. Rows that are not scores of
    a hypothesis (means over tasks, selection scores, counts, search runs) have ``hypothesis`` None."""
    draw = "" if job.get("draw") is None else f",draw={job['draw']}"
    cells = [(task, m, v, hypothesis_of(job)) for task, scores in out["scores"]["per_task"].items() for m, v in scores.items()]
    cells += [("mean", "score", out["scores"]["score"], None), ("mean", "selection_score", out["selection"]["score"], None),
              ("mean", "one_class_tasks", out["one_class_tasks"], None),
              ("mean", "undefined_tasks", out["scores"]["undefined"], None)]
    shared = {
        "config_hash": config_hash({k: job[k] for k in ("log", "source", "input", "method", "cfg", "training")}),
        "git_commit": commit, "seed": job["seed"], "dataset": job["log"], "method": job["method"],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": out["wall_seconds"], "device": "cpu", "collapsed": out["record"].get("void"),
    }
    extra = {"split": split, "job": job_key(job), "input": job["input"], "source": job["source"], "tasks": job["tasks"],
             "labels": fraction, "stage": job["stage"], "config_id": job["config_id"]}
    rows = []
    for task, metric, value, hypothesis in cells:
        row = {**shared, "setting": f"labels={fraction:g},task={task}{draw}", "metric": metric, "value": value}
        rows.append({**{f: row[f] for f in ROW_FIELDS}, "hypothesis": hypothesis, **extra})
    return rows


def label_seed_of(job: dict) -> int | None:
    """Own label draws for every pretraining seed in the ``draw=`` analysis."""
    return None if job.get("draw") is None else 1000 * (job["seed"] + 1) + job["draw"]


def run_job(root: Path, job: dict, commit: str) -> tuple[list[dict], list[dict]]:
    """Development run: scores on validation cases. Returns result rows and per-prefix records."""
    torch.set_num_threads(1)
    # deterministic mode also fills new memory with NaN, a debugging aid that costs time here
    torch.utils.deterministic.fill_uninitialized_memory = False
    study, source = (get_study(root, job[k], job["input"]) for k in ("log", "source"))
    study = study.only(study.names(job["tasks"]))
    rows, details = [], []
    for fraction in job["fractions"]:
        out = evaluate_method(root, study, source, job["input"], job["method"], job["cfg"], job["seed"], fraction,
                              job["training"], study.val, label_seed_of(job))
        new = result_rows(job, fraction, out, commit, "val")
        rows += new
        tag = {k: new[0][k] for k in ("job", "seed", "dataset", "method", "input", "source", "tasks", "labels", "stage", "config_id")}
        stop = job["training"].get("pretrain", {}).get("stop", "loss")
        details.append({**tag, "cfg": job["cfg"], "stop": stop, "choices": out["choices"], "record": out["record"],
                        "n_train_cases": out["n_train_cases"], "n_selection_cases": out["n_selection_cases"],
                        "wall_seconds": out["wall_seconds"], "per_prefix": out["scores"]["per_prefix"]})
    return rows, details


# --------------------------------------------------------------------------------------
# Test split: guard and confirmatory run
# --------------------------------------------------------------------------------------


def check_test_access(confirmatory: bool, config_path: Path, root: Path) -> tuple[Path, Path]:
    """Raise unless test cases may be read. Returns the configuration and the access log."""
    if confirmatory is not True:
        raise PermissionError("test cases need the explicit --confirmatory flag")
    final, path = (root / "configs/final").resolve(), Path(config_path).resolve()
    if not path.is_file() or not path.is_relative_to(final):
        raise PermissionError(f"test cases need a frozen configuration under {final}")
    access = root / "results/TEST_ACCESS.md"
    if not access.exists():
        raise PermissionError(f"{access} is missing")
    return path, access


def authorise_test(confirmatory: bool, config_path: Path, root: Path, purpose: str) -> None:
    """Allow one read of a test split, and log it, or raise."""
    path, access = check_test_access(confirmatory, config_path, root)
    text = access.read_text()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = (f"| {now} | `eventlog_experiment.py`, commit {git_commit(root)} | Test prefixes and labels, for "
            f"`{path.relative_to(root.resolve())}` | {purpose} | Yes, confirmatory scores |\n")
    access.write_text(text + ("" if text.endswith("\n") else "\n") + line)


def load_test_cases(log, study: Study, confirmatory: bool, config_path: Path, root: Path, purpose: str) -> Cases:
    """Test cases with the prefixes that ``PreparedLog.prefixes`` allows. Never used in development.

    The extra tasks are scored on the prefixes that are allowed for every outcome or, for cases
    without a label, on those that end inside the test period."""
    authorise_test(confirmatory, config_path, root, purpose)
    ids = log.split.ids("test")
    row = pd.Series(np.arange(len(ids)), index=ids)
    events = log.events[log.events["case_id"].isin(ids)]
    usable = np.zeros((len(ids), study.max_len, len(study.tasks)), dtype=bool)
    target = np.full(usable.shape, np.nan)
    y = log.y.loc[ids]
    for t, task in enumerate(study.tasks):
        if task.kind == "binary":
            p = log.prefixes(task.name)
            p = p[(p["split"] == "test") & (p["k"] <= study.max_len)]
            at = row[p["case_id"]].to_numpy(), p["k"].to_numpy() - 1
            usable[(*at, t)] = True
            target[(*at, t)] = p["y"]
        else:
            cut = log.cut.loc[ids].where(y.notna()).min(axis=1).fillna(np.inf)
            e = events[log.split.evaluable(events["timestamp"]) & (events["k"] <= events["case_id"].map(cut))]
            e = e[e["k"] <= study.max_len]
            usable[row[e["case_id"]].to_numpy(), e["k"].to_numpy() - 1, t] = True
            process = process_targets(events, ids, study.max_len, study.next_activities)
            target[..., t] = process[..., (NEXT_ACTIVITY, REMAINING_TIME).index(task.name)]
    cases = pad_cases(events, ids, outcome_strata(y.to_numpy(float)), target, usable, np.zeros(len(ids), dtype=np.int64),
                      study.activities, study.resources, study.max_len)
    return cases.take(cases.length > 0)


def prediction_table(cases: Cases, p: np.ndarray, tasks) -> pd.DataFrame:
    """One row per case, prefix length and task: label and score (a probability, a class or days)."""
    parts = []
    for t, task in enumerate(tasks):
        i, k, y = task_rows(cases, t)
        parts.append(pd.DataFrame({"case_id": cases.ids[i].astype(str), "prefix_length": k + 1, "task": task.name,
                                   "label": y.astype(float), "score": p[i, k, t].astype(float)}))
    return pd.concat(parts, ignore_index=True)


def run_confirmatory(root: Path, config_path: Path, confirmatory: bool, load=load_log) -> list[dict]:
    """Score one frozen arm on the test split. Rows go to ``results/results_eventlog.jsonl`` and the
    prediction for every prefix to a parquet file beside it, named after log, source, input, tasks and arm."""
    check_test_access(confirmatory, config_path, root)  # before the log is opened
    spec = yaml.safe_load(Path(config_path).read_text())
    torch.set_num_threads(1)
    group = spec.get("tasks", "outcome")
    study, source = (get_study(root, spec[k], spec["input"]) for k in ("log", "source"))
    study = study.only(study.names(group))
    test = load_test_cases(load(spec, spec["log"]), study, confirmatory, config_path, root, f"confirmatory run of {spec['method']}")
    commit, rows, tables = git_commit(root), [], []
    for seed in spec["seeds"]:
        for draw in spec.get("draws") or [None]:
            for fraction in spec["label_fractions"]:
                per, key = spec["config_per_fraction"], f"{fraction:g}"  # configuration and training settings
                cfg, training = (spec[k][key] if per else spec[k] for k in ("config", "training"))
                job = {"log": spec["log"], "source": spec["source"], "input": spec["input"], "method": spec["method"],
                       "cfg": cfg, "training": training, "seed": seed, "stage": "confirmatory", "config_id": "final",
                       "tasks": group, "fractions": [fraction], "draw": draw}
                out = evaluate_method(root, study, source, spec["input"], spec["method"], cfg, seed, fraction,
                                      training, test, label_seed_of(job))
                rows += result_rows(job, fraction, out, commit, "test")
                table = prediction_table(test, out["predictions"], study.tasks)
                tables.append(table.assign(dataset=spec["log"], source=spec["source"], input=spec["input"],
                                           method=spec["method"], hypothesis=hypothesis_of(job), seed=seed,
                                           labels=fraction, draw=draw))
    append_jsonl(root / "results/results_eventlog.jsonl", rows)
    name = "_".join(("predictions", spec["log"], "from", spec["source"], spec["input"], group, spec["method"]))
    pd.concat(tables, ignore_index=True).to_parquet(root / f"results/{name}.parquet", index=False)
    return rows
