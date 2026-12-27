"""Development phase of the H5 failure-monitoring study on MAADBench-Full.

Usage: uv run python scripts/run_monitor.py STAGE [--config configs/monitor/dev.yaml]
Stages, in order:
  embed    frozen text embeddings of the development rooms
  time     one configuration on one fold, with its training curve; reads no outcome of a failed run
  search   random search by grouped cross-validation, our method and the learned comparator
  final    selected configurations and controls with every seed; writes configs/monitor/selected/
  analyse  baselines, tables, controls and sensitivity analyses
Reads training and validation rooms only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from eventjepa import monitor as m

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "configs" / "monitor" / "selected"
CONTROLS = ("jepa_frozen_predictor", "jepa_shuffled_target")
# Diagnostic, not in the brief and not used for selection: the held-out loss that stops training
# grows with the variance of the targets, so it can stop our method early. This variant stops on
# the loss divided by that variance.
DIAGNOSTIC = "jepa_normalised_stop"
BASELINES = ("random", "markov", "mahalanobis", "text_length")


def git_commit() -> str:
    """HEAD, with -dirty for uncommitted files (as in eventjepa.pipeline)."""
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


class Study:
    def __init__(self, path: Path):
        self.cfg = cfg = yaml.safe_load(path.read_text())
        torch.set_num_threads(cfg["threads"])
        self.out = ROOT / cfg["out_dir"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.commit = git_commit()
        self.schema = m.Schema(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["schema"].items()})
        self.runs = m.load_runs(ROOT / cfg["split"], ROOT / cfg["data_dir"], self.schema)
        self.steps = [r.steps for r in self.runs]
        self.failed = np.array([not r.success for r in self.runs])
        self.tasks = np.array([r.task_id for r in self.runs])
        self.rooms = np.array([r.room for r in self.runs])
        sets = m.linked_rooms(self.runs)
        f = cfg["folds"]
        self.folds = []  # (name, training runs, early-stopping runs, evaluated runs)
        every = set(self.rooms)
        for i, held in enumerate(m.grouped_folds(sets, f["n"], f["seed"])):
            self.folds.append(self.fold(str(i), sets, every - set(held), set(held), f["seed"] + i))
        split = json.loads((ROOT / cfg["split"]).read_text())
        # Rehearsal of the confirmatory protocol: fit on training rooms, score validation rooms.
        self.rehearsal = self.fold("val", sets, set(split["train"]), set(split["val"]), f["seed"])
        self.fold_of = np.empty(len(self.runs), int)
        for i, (_, _, _, ev) in enumerate(self.folds):
            self.fold_of[ev] = i

    def fold(self, name, sets, train_rooms, eval_rooms, seed):
        inner = m.inner_split(sets, train_rooms, self.cfg["folds"]["inner_share"], seed)
        where = [np.flatnonzero(np.isin(self.rooms, sorted(s))) for s in (train_rooms - inner, inner, eval_rooms)]
        return name, *where

    def load_features(self):
        cache = ROOT / self.cfg["text_embedding"]["cache_dir"]
        data = np.load(cache / "vectors.npz")
        meta = json.loads((cache / "meta.json").read_text())
        assert meta["revision"] == self.cfg["text_embedding"]["revision"]
        self.features = m.build_features(self.steps, dict(zip(data["keys"].tolist(), data["vectors"])), self.schema)

    def good(self, idx):
        return idx[~self.failed[idx]]

    def row(self, **known):
        base = {"config_hash": None, "git_commit": self.commit, "seed": None, "dataset": self.cfg["dataset"],
                "method": None, "k": None,
                "metric": None, "value": None, "n_tasks": None, "n_pairs": None, "fold": None,
                "wall_seconds": None, "collapsed": None}
        base |= known | {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(self.out / "results.jsonl", "a") as f:
            f.write(json.dumps(base) + "\n")

    def fit(self, kind, model, seed, fold):
        name, train, inner, _ = fold
        training = self.cfg["training"] | ({"stop_on": "normalised"} if kind == DIAGNOSTIC else {})
        monitor, history = m.fit_monitor(
            "jepa" if kind == DIAGNOSTIC else kind, self.features.take(self.good(train)), self.features.take(self.good(inner)), model,
            training, seed)
        with open(self.out / "train_log.jsonl", "a") as f:
            for h in history:
                f.write(json.dumps({"kind": kind, "config_hash": m.config_hash(model), "seed": seed,
                                    "fold": name} | h) + "\n")
        return monitor, history

    def cross_validate(self, kind, model, seed, scrambled=False):
        """Out-of-fold errors of every development run; every fold uses its own model. A run without
        a transition gets the mean error of the fold's successful training runs."""
        start = time.time()
        n = len(self.runs)
        errors = np.full((n, m.MAX_K - 1), np.nan)
        mixed = {k: np.full((n, m.MAX_K - 1), np.nan) for k in self.cfg["prefix_lengths"]}
        histories = []
        for fold in self.folds:
            monitor, history = self.fit(kind, model, seed, fold)
            f = self.features.take(fold[3])
            errors[fold[3]] = self.fill(monitor, fold, monitor.errors(f))
            for k in mixed if scrambled else ():
                scrambled_errors = monitor.errors(m.scramble(f, k, np.random.default_rng([seed, k])))
                mixed[k][fold[3]] = self.fill(monitor, fold, scrambled_errors)
            histories.append(history)
        void = any(h["collapsed"] for history in histories for h in history)
        return errors, mixed, histories, void, time.time() - start

    def fill(self, monitor, fold, errors):
        reference = monitor.errors(self.features.take(self.good(fold[1])))
        empty = np.isnan(errors).all(1)
        errors[empty] = np.nanmean(reference, axis=0)
        return errors

    def path(self, kind, model, seed):
        folder = self.out / "errors"
        folder.mkdir(exist_ok=True)
        return folder / f"{kind}_{m.config_hash(model)}_s{seed}.npz"

    def table(self, scores, keep=None):
        keep = np.ones(len(self.runs), bool) if keep is None else keep
        return m.pair_table(np.asarray(scores)[keep], self.failed[keep], self.tasks[keep])

    def interval(self, table, minus=None, cluster=lambda t: t):
        b = self.cfg["bootstrap"]
        return m.bootstrap(table, b["resamples"], b["seed"], minus, cluster)


def configs(study, kind):
    s = study.cfg["search"]
    space = dict(s["space"])
    if kind == "next_embedding":  # no target encoder and no regulariser, so these do not exist
        del space["tau"], space["weights"]
    found = m.draw_configs(space, s["n_configs"], s["seed"])
    return [{"tau": None, "weights": [1, 0, 0]} | c for c in found]


def stage_embed(study):
    from sentence_transformers import SentenceTransformer

    c = study.cfg["text_embedding"]
    cache = ROOT / c["cache_dir"]
    cache.mkdir(parents=True, exist_ok=True)
    field = study.schema.text_field
    texts = {m.content_key(s[field]): s[field] for steps in study.steps for s in steps}
    keys = sorted(texts)
    model = SentenceTransformer(c["model"], revision=c["revision"], device="cpu", token=False)
    model.max_seq_length = c["max_seq_length"]
    counts = np.array([len(i) for i in model.tokenizer([texts[k] for k in keys], verbose=False)["input_ids"]])
    start = time.time()
    vectors = model.encode([texts[k] for k in keys], batch_size=64, normalize_embeddings=True,
                           show_progress_bar=True)
    np.savez(cache / "vectors.npz", keys=np.array(keys), vectors=vectors.astype(np.float32))
    in_prefix = [m.content_key(s[field]) for steps in study.steps for s in steps[: m.MAX_K]]
    length = dict(zip(keys, counts))
    meta = {
        "model": c["model"], "revision": c["revision"], "max_seq_length": c["max_seq_length"],
        "normalised": True, "distinct_texts": len(keys), "steps": sum(map(len, study.steps)),
        "share_distinct_texts_truncated": float((counts > c["max_seq_length"]).mean()),
        "share_prefix_steps_truncated": float(np.mean([length[k] > c["max_seq_length"] for k in in_prefix])),
        "median_tokens": float(np.median(counts)), "seconds": time.time() - start,
        "rooms": sorted(set(study.rooms)), "file_bytes": (cache / "vectors.npz").stat().st_size,
    }
    (cache / "meta.json").write_text(json.dumps(meta, indent=1))
    print({k: v for k, v in meta.items() if k != "rooms"})


def stage_time(study):
    study.load_features()
    for kind in ("jepa", "next_embedding"):
        for model in configs(study, kind)[:3]:
            start = time.time()
            _, history = study.fit(kind, model, 0, study.folds[0])
            print(kind, model, f"{time.time() - start:.1f}s, {len(history)} epochs", flush=True)
            for h in history[:12] + history[12::8]:
                print("  " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in h.items()))


def stage_search(study):
    study.load_features()
    found = []
    for kind in ("jepa", "next_embedding"):
        for i, model in enumerate(configs(study, kind)):
            errors, _, histories, void, seconds = study.cross_validate(kind, model, 0)
            np.savez(study.path(kind, model, 0), errors=errors)
            best = [next(h for h in hist if h["selected"]) for hist in histories]
            entry = {
                "kind": kind, "index": i, "config": model, "config_hash": m.config_hash(model),
                "seconds": seconds, "void": void, "epochs_run": [len(h) for h in histories],
                "epochs_kept": [b["epoch"] for b in best],
                "held_prediction": float(np.mean([b["held_prediction"] for b in best])),
                "held_normalised": float(np.mean([b["held_normalised"] for b in best])),
                "std": float(np.mean([b["embedding_std_mean"] for b in best])),
                "std_lowest_any_epoch": min(h["embedding_std_mean"] for hist in histories for h in hist),
                "participation_ratio": float(np.mean([b["participation_ratio"] for b in best])),
                "auroc": {}, "wins_by_fold": {},
            }
            for k in study.cfg["prefix_lengths"]:
                scores = m.prefix_mean(errors, k)
                t = study.table(scores)
                entry["auroc"][k] = t.auroc
                common = {"config_hash": entry["config_hash"], "seed": 0, "method": kind, "k": k,
                          "metric": "within_task_auroc", "wall_seconds": seconds, "collapsed": void}
                study.row(**common, value=t.auroc, n_tasks=len(t.tasks), n_pairs=int(t.pairs.sum()), fold="cv")
                per = []
                for f in range(len(study.folds)):
                    tf = study.table(scores, study.fold_of == f)
                    per.append([float(tf.wins.sum()), float(tf.pairs.sum())])
                    study.row(**common, value=tf.auroc, n_tasks=len(tf.tasks), n_pairs=int(tf.pairs.sum()), fold=f)
                entry["wins_by_fold"][k] = per
            found.append(entry)
            print(kind, i, model, {k: round(v, 3) for k, v in entry["auroc"].items()}, "void" if void else "",
                  f"{seconds:.0f}s", flush=True)
            (study.out / "search.json").write_text(json.dumps(found, indent=1))


def select(study):
    """Best configuration and k of our method; best configuration of the comparator at that k."""
    found = json.loads((study.out / "search.json").read_text())
    ours = [e for e in found if e["kind"] == "jepa" and not e["void"]]
    theirs = [e for e in found if e["kind"] == "next_embedding"]
    k, best = max(((k, e) for e in ours for k in e["auroc"]), key=lambda x: x[1]["auroc"][x[0]])
    comparator = max(theirs, key=lambda e: e["auroc"][k])
    return int(k), best, comparator


def nested_estimate(entries, ks):
    """Selection-free estimate: (configuration, k) for a fold is chosen on the other folds' pairs."""
    options = [np.array(e["wins_by_fold"][str(k)]) for e in entries for k in ks]
    wins = pairs = 0.0
    for f in range(len(options[0])):
        other = [np.delete(o, f, axis=0).sum(0) for o in options]
        pick = options[int(np.argmax([w / p for w, p in other]))][f]
        wins, pairs = wins + pick[0], pairs + pick[1]
    return wins / pairs


def stage_final(study):
    study.load_features()
    k, best, comparator = select(study)
    print("selected k", k, best["config"], comparator["config"], flush=True)
    plan = [("jepa", best["config"]), ("next_embedding", comparator["config"])]
    plan += [(control, best["config"]) for control in (*CONTROLS, DIAGNOSTIC)]
    for kind, model in plan:
        for seed in study.cfg["seeds"]:
            errors, mixed, histories, void, seconds = study.cross_validate(kind, model, seed, scrambled=True)
            monitor, history = study.fit(kind, model, seed, study.rehearsal)
            ev = study.rehearsal[3]
            rehearsal = np.full_like(errors, np.nan)
            rehearsal[ev] = study.fill(monitor, study.rehearsal, monitor.errors(study.features.take(ev)))
            best_epochs = [next(h for h in hist if h["selected"]) for hist in histories]
            np.savez(study.path(kind, model, seed), errors=errors, rehearsal=rehearsal,
                     void=void, void_rehearsal=any(h["collapsed"] for h in history),
                     std=[b["embedding_std_mean"] for b in best_epochs],
                     std_lowest=min(h["embedding_std_mean"] for hist in histories for h in hist),
                     pr=[b["participation_ratio"] for b in best_epochs],
                     normalised=[b["held_normalised"] for b in best_epochs],
                     epochs=[b["epoch"] for b in best_epochs],
                     **{f"scrambled{q}": v for q, v in mixed.items()})
            for q in study.cfg["prefix_lengths"]:
                t = study.table(m.prefix_mean(errors, q))
                study.row(config_hash=m.config_hash(model), seed=seed, method=kind, k=q,
                          metric="within_task_auroc", value=t.auroc, n_tasks=len(t.tasks),
                          n_pairs=int(t.pairs.sum()), fold="cv", wall_seconds=seconds, collapsed=void)
            print(kind, seed, f"{seconds:.0f}s", "void" if void else "", flush=True)
    write_selected(study, k, best, comparator)


def write_selected(study, k, best, comparator):
    SELECTED.mkdir(parents=True, exist_ok=True)
    cfg = study.cfg
    shared = {"k": k, "statistic": "within_task_auroc", "text_embedding": cfg["text_embedding"]}
    learned = {"training": cfg["training"], "seeds": cfg["seeds"],
               "early_stopping": {"inner_share": cfg["folds"]["inner_share"], "seed": cfg["folds"]["seed"]}}
    files = {
        "jepa": {"model": best["config"], "config_hash": best["config_hash"]} | learned,
        "next_embedding": {"model": comparator["config"], "config_hash": comparator["config_hash"]} | learned,
        "random": {"seeds": cfg["seeds"]},
        "markov": {"order": 1, "smoothing": "add-one"},
        "mahalanobis": {"shrinkage": "ledoit-wolf", "input": "mean text embedding of the prefix"},
        "text_length": {"unit": "characters", "orientation": "longer is more likely to fail"},
        "supervised_probe": {"input": "mean text embedding of the prefix", "c_grid": cfg["probe_c"],
                             "role": "reference, uses outcomes of training rooms"},
    }
    files |= {c: {"model": best["config"], "config_hash": best["config_hash"], "role": "control"} | learned
              for c in CONTROLS}
    for name, content in files.items():
        (SELECTED / f"{name}.yaml").write_text(yaml.safe_dump({"method": name} | content | shared, sort_keys=False))


def baseline_scores(study, folds, ks):
    """{(method, k): [scores per seed]}, out of fold; only the random score has several seeds."""
    n, out, chosen = len(study.runs), {}, {}
    for k in ks:
        # Random scores do not depend on k; one draw per seed keeps the k columns comparable.
        out["random", k] = [np.random.default_rng([20261227, s]).random(n) for s in study.cfg["seeds"]]
        out["text_length", k] = [m.text_length(study.steps, k, study.schema.text_field)]
        for name in ("markov", "mahalanobis", "supervised_probe"):
            out[name, k] = [np.full(n, np.nan)]
        for name, train, inner, ev in folds:
            good, f = study.features.take(study.good(np.r_[train, inner])), study.features.take(ev)
            out["markov", k][0][ev] = m.fill_missing(m.markov_surprise(good, f, k), m.markov_surprise(good, good, k))
            out["mahalanobis", k][0][ev] = m.mahalanobis(good, f, k)
            both = np.r_[train, inner]
            p, c = m.supervised_probe(study.features.take(both), study.failed[both].astype(int),
                                      np.isin(both, inner), f, k, study.cfg["probe_c"])
            out["supervised_probe", k][0][ev] = p
            chosen[f"{name},k={k}"] = c
    return out, chosen


def stage_analyse(study):
    study.load_features()
    log = study.out / "results.jsonl"  # summary rows have no seed; a repeated analysis replaces them
    log.write_text("".join(x + "\n" for x in log.read_text().splitlines() if json.loads(x)["seed"] is not None))
    cfg, ks = study.cfg, study.cfg["prefix_lengths"]
    k_sel, best, comparator = select(study)
    found = json.loads((study.out / "search.json").read_text())
    scores, probe_c = baseline_scores(study, study.folds, ks)
    learned = {kind: [dict(np.load(study.path(kind, e["config"], s))) for s in cfg["seeds"]]
               for kind, e in [("jepa", best), ("next_embedding", comparator), *((c, best) for c in (*CONTROLS, DIAGNOSTIC))]}
    for kind, files in learned.items():
        for k in ks:
            scores[kind, k] = [m.prefix_mean(f["errors"], k) for f in files]
    order = ["jepa", "next_embedding", *BASELINES, *CONTROLS, DIAGNOSTIC, "supervised_probe"]
    room = lambda task: task.rsplit("/", 2)[0]  # noqa: E731
    result = {"selected_k": k_sel, "jepa": best["config"], "comparator": comparator["config"],
              "probe_c": probe_c, "table": {}, "differences": {}, "sensitivity": {}, "rehearsal": {}}

    full = {}
    for method in order:
        for k in ks:
            tables = [study.table(s) for s in scores[method, k]]
            t = full[method, k] = m.average_tables(tables)
            values = [x.auroc for x in tables]
            pooled = [m.pooled_auroc(s, study.failed, study.fold_of) for s in scores[method, k]]
            result["table"][f"{method},{k}"] = {
                "auroc": t.auroc, "ci": study.interval(t), "ci_room": study.interval(t, cluster=room),
                "seeds": values, "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "pooled": float(np.mean(pooled)), "n_tasks": len(t.tasks), "n_pairs": int(t.pairs.sum()),
                "tied_pairs": None if len(tables) > 1 else int(tied_pairs(study, scores[method, k][0])),
            }
            for metric, value in (("within_task_auroc_mean", t.auroc), ("pooled_auroc", float(np.mean(pooled)))):
                study.row(method=method, k=k, metric=metric, value=value, n_tasks=len(t.tasks),
                          n_pairs=int(t.pairs.sum()), fold="cv")
    for method in order[1:]:
        for k in ks:
            a, b = full["jepa", k], full[method, k]
            result["differences"][f"{method},{k}"] = {
                "value": a.auroc - b.auroc, "ci": study.interval(a, b), "ci_room": study.interval(a, b, room)}

    timed_out = np.array([r.timed_out for r in study.runs])
    timed_prefix = np.array([any("LLM call timed out" in s[study.schema.text_field] for s in r.steps[:k_sel]) for r in study.runs])
    domain, worker = np.array([r.domain for r in study.runs]), np.array([r.worker_model for r in study.runs])
    subsets = {"all": np.ones(len(study.runs), bool), "without timed-out runs": ~timed_out,
               "without runs timed out inside the prefix (not pre-specified)": ~timed_prefix}
    subsets |= {f"domain {d}": domain == d for d in sorted(set(domain))}
    subsets |= {f"worker {w}": worker == w for w in sorted(set(worker))}
    for name, keep in subsets.items():
        result["sensitivity"][name] = {"runs": int(keep.sum()), "failed": int(study.failed[keep].sum())}
        for method in order:
            t = m.average_tables([study.table(s, keep) for s in scores[method, k_sel]])
            result["sensitivity"][name][method] = {"auroc": t.auroc, "ci": study.interval(t),
                                                   "ci_room": study.interval(t, cluster=room),
                                                   "n_tasks": len(t.tasks), "n_pairs": int(t.pairs.sum())}
            study.row(method=method, k=k_sel, metric=f"within_task_auroc[{name}]", value=t.auroc,
                      n_tasks=len(t.tasks), n_pairs=int(t.pairs.sum()), fold="cv")

    val = np.isin(np.arange(len(study.runs)), study.rehearsal[3])
    rehearsal_scores, _ = baseline_scores(study, [study.rehearsal], [k_sel])
    for kind, files in learned.items():
        rehearsal_scores[kind, k_sel] = [m.prefix_mean(f["rehearsal"], k_sel) for f in files]
    for method in order:
        t = m.average_tables([study.table(s, val) for s in rehearsal_scores[method, k_sel]])
        result["rehearsal"][method] = {"auroc": t.auroc, "ci": study.interval(t),
                                       "ci_room": study.interval(t, cluster=room), "n_tasks": len(t.tasks),
                                       "n_pairs": int(t.pairs.sum())}
        study.row(method=method, k=k_sel, metric="within_task_auroc", value=t.auroc, n_tasks=len(t.tasks),
                  n_pairs=int(t.pairs.sum()), fold="train->val")

    result["scrambled"] = {}
    for kind, files in learned.items():
        for k in ks:
            intact = np.array(scores[kind, k])
            mixed = np.array([m.prefix_mean(f[f"scrambled{k}"], k) for f in files])
            valid = np.array([len(steps) > 1 for steps in study.steps])
            shift = mean_table(study, (mixed - intact).mean(0))
            higher = (mixed > intact)[:, valid]
            result["scrambled"][f"{kind},{k}"] = {
                "shift": shift.auroc, "shift_ci": study.interval(shift),
                "shift_ci_room": study.interval(shift, cluster=room),
                "share_higher": float(higher.mean()), "by_seed": higher.mean(1).tolist(),
                "share_higher_successful": float((mixed > intact)[:, valid & ~study.failed].mean()),
                "share_higher_failed": float((mixed > intact)[:, valid & study.failed].mean()),
                "mean_intact": float(intact[:, valid].mean()), "mean_scrambled": float(mixed[:, valid].mean())}
            study.row(method=kind, k=k, metric="share_scrambled_above_intact", value=float(higher.mean()), fold="cv")

    write_score_rows(study, k_sel, scores, rehearsal_scores, learned, best, comparator)
    result["training"] = {kind: {
        "void": [bool(f["void"]) for f in files], "void_rehearsal": [bool(f["void_rehearsal"]) for f in files],
        "std": float(np.mean([f["std"] for f in files])), "std_lowest": float(min(f["std_lowest"] for f in files)),
        "pr": float(np.mean([f["pr"] for f in files])),
        "normalised": float(np.mean([f["normalised"] for f in files])),
        "epochs": np.concatenate([f["epochs"] for f in files]).tolist()} for kind, files in learned.items()}
    result["nested"] = {
        "jepa": nested_estimate([e for e in found if e["kind"] == "jepa" and not e["void"]], ks),
        "next_embedding": nested_estimate([e for e in found if e["kind"] == "next_embedding"], ks)}

    # Context and leak checks.
    lengths = np.array([len(s) for s in study.steps])
    result["context"] = {
        "runs": len(study.runs), "failed": int(study.failed.sum()), "rooms": len(set(study.rooms)),
        "tasks": len(set(study.tasks)), "rooms_with_mixed_tasks": len({room(t) for t in full["jepa", 2].tasks}),
        "fold_rooms": [len(set(study.rooms[f[3]])) for f in study.folds],
        "fold_pairs": [int(study.table(scores["jepa", 2][0], study.fold_of == i).pairs.sum())
                       for i in range(len(study.folds))],
        "fold_training_successes": [len(study.good(f[1])) for f in study.folds],
        "fewer_steps_whole_run": study.table(-lengths).auroc,
        "runs_shorter_than_4": int((lengths < 4).sum()),
        "runs_shorter_than_4_in_mixed_tasks": int(((lengths < 4) & np.isin(study.tasks, full["jepa", 2].tasks)).sum()),
        "timed_out_runs": int(timed_out.sum()), "timed_out_failed": int((timed_out & study.failed).sum()),
        "timed_out_in_prefix": int(timed_prefix.sum()),
        "timeout_in_prefix_score": study.table(timed_prefix.astype(float)).auroc,
        "same_agent_and_action_prefix_pairs": {k: same_prefix(study, k) for k in ks},
    }
    # Post hoc checks: how far a bare "a call timed out in the prefix" flag gets, and whether the five
    # random draws of the random baseline are typical.
    result["checks"] = {"timeout_flag": {}}
    for k in ks:
        flag = study.table([float(any("LLM call timed out" in s[study.schema.text_field] for s in steps[:k]))
                            for steps in study.steps])
        result["checks"]["timeout_flag"][k] = {
            "auroc": flag.auroc, "ci": study.interval(flag), "ci_room": study.interval(flag, cluster=room),
            **{f"{x}_minus_flag": [full[x, k].auroc - flag.auroc, study.interval(full[x, k], flag),
                                   study.interval(full[x, k], flag, room)] for x in ("jepa", "next_embedding")}}
    draws = [study.table(np.random.default_rng(10_000 + i).random(len(study.runs))).auroc for i in range(2000)]
    result["checks"]["random_2000_draws"] = {"mean": float(np.mean(draws)), "sd_one_seed": float(np.std(draws))}
    (study.out / "analysis.json").write_text(json.dumps(result, indent=1))
    (study.out / "tables.md").write_text(markdown_tables(result, found, order, ks))


def markdown_tables(result, found, order, ks):
    """The Markdown tables of the report, from the numbers of ``analysis.json`` and ``search.json``."""
    ci = lambda x: f"[{x[0]:.3f}, {x[1]:.3f}]"  # noqa: E731
    out, k_sel = [], result["selected_k"]

    def add(title, head, rows):
        out.extend([f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
        out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        out.append("")

    rows = []
    for method in order:
        for k in ks:
            e = result["table"][f"{method},{k}"]
            rows.append([method, k, f"{e['auroc']:.3f}", ci(e["ci"]), ci(e["ci_room"]),
                         "" if e["sd"] is None else f"{e['sd']:.3f}",
                         "" if e["tied_pairs"] is None else e["tied_pairs"], f"{e['pooled']:.3f}"])
    add("Development table", ["Method", "k", "Within-task AUROC", "95% over tasks", "95% over rooms",
                              "SD over seeds", "Tied pairs", "Pooled AUROC (secondary)"], rows)
    add("JEPA minus each other method, paired", ["Method", "k", "Difference", "95% over tasks", "95% over rooms"],
        [[*key.split(","), f"{e['value']:+.3f}", ci(e["ci"]), ci(e["ci_room"])]
         for key, e in result["differences"].items()])
    rows = []
    for e in found:
        c = e["config"]
        rows.append([e["kind"], e["index"], c["width"], c["depth"], c["dropout"], c["lr"], c["tau"] or "",
                     c["weights"] if c["tau"] else "", *(f"{e['auroc'][str(k)]:.3f}" for k in ks),
                     f"{e['held_normalised']:.2f}", f"{np.mean(e['epochs_kept']):.0f}", f"{e['std']:.2f}",
                     f"{e['std_lowest_any_epoch']:.2f}", f"{e['participation_ratio']:.1f}",
                     "yes" if e["void"] else "no", f"{e['seconds']:.0f}", f"`{e['config_hash']}`"])
    add("Search, seed 0", ["Method", "#", "Width", "Depth", "Dropout", "LR", "EMA", "Weights",
                           *(f"AUROC k={k}" for k in ks), "Held-out error / target variance", "Mean epoch kept",
                           "Embedding SD", "Lowest SD, any epoch", "Participation ratio", "Void", "Seconds",
                           "Config hash"], rows)
    add("Scrambled order", ["Method", "k", "Scrambled minus intact", "95% over tasks", "95% over rooms",
                            "Share of runs higher", "Successful", "Failed", "Mean intact", "Mean scrambled"],
        [[*key.split(","), f"{e['shift']:+.3f}", ci(e["shift_ci"]), ci(e["shift_ci_room"]),
          *(f"{e[n]:.3f}" for n in ("share_higher", "share_higher_successful", "share_higher_failed",
                                    "mean_intact", "mean_scrambled"))] for key, e in result["scrambled"].items()])
    for name, e in result["sensitivity"].items():
        add(f"Sensitivity, k={k_sel}: {name} ({e['runs']} runs, {e['failed']} failed; "
            f"{e['jepa']['n_tasks']} mixed tasks, {e['jepa']['n_pairs']} pairs)",
            ["Method", "Within-task AUROC", "95% over tasks", "95% over rooms"],
            [[x, f"{e[x]['auroc']:.3f}", ci(e[x]["ci"]), ci(e[x]["ci_room"])] for x in order])
    e = result["rehearsal"]
    add(f"Fitted on training rooms, scored on validation rooms, k={k_sel} "
        f"({e['jepa']['n_tasks']} mixed tasks, {e['jepa']['n_pairs']} pairs)",
        ["Method", "Within-task AUROC", "95% over tasks", "95% over rooms"],
        [[x, f"{e[x]['auroc']:.3f}", ci(e[x]["ci"]), ci(e[x]["ci_room"])] for x in order])
    add("Training diagnostics, 5 seeds by 5 folds", ["Method", "Void seeds", "Embedding SD", "Lowest SD, any epoch",
                                                     "Participation ratio", "Held-out error / target variance",
                                                     "Epoch kept: median (range)"],
        [[x, sum(t["void"]) + sum(t["void_rehearsal"]), f"{t['std']:.2f}", f"{t['std_lowest']:.2f}", f"{t['pr']:.1f}",
          f"{t['normalised']:.2f}", f"{np.median(t['epochs']):.0f} ({min(t['epochs'])} to {max(t['epochs'])})"]
         for x, t in result["training"].items()])
    return "\n".join(out)


# Method names of the result-row format in reports/stats_notes.md.
ROW_NAMES = {"jepa": "jepa", "next_embedding": "next_step_embedding", "random": "random",
             "markov": "markov1_surprise", "mahalanobis": "mahalanobis", "text_length": "text_length",
             "supervised_probe": "supervised_probe", "jepa_frozen_predictor": "jepa_random_predictor",
             "jepa_shuffled_target": "jepa_shuffled_target"}


def write_score_rows(study, k, scores, rehearsal_scores, learned, best, comparator):
    """One row per seed and run at the selected k. Rewritten as a whole by every analysis."""
    hashes = {"next_embedding": comparator["config_hash"]} | {n: best["config_hash"] for n in ("jepa", *CONTROLS)}
    out = {"results_scores.jsonl": [], "results_scores_rehearsal.jsonl": []}
    for method, name in ROW_NAMES.items():
        files = learned.get(method)
        parts = [("results_scores.jsonl", "intact", scores[method, k], range(len(study.runs)), "void"),
                 ("results_scores_rehearsal.jsonl", "intact", rehearsal_scores[method, k], study.rehearsal[3],
                  "void_rehearsal")]
        if files:
            mixed = [m.prefix_mean(f[f"scrambled{k}"], k) for f in files]
            parts.append(("results_scores.jsonl", "scrambled", mixed, range(len(study.runs)), "void"))
        for target, order, by_seed, rows, void in parts:
            for i, values in enumerate(by_seed):
                for r in rows:
                    run = study.runs[r]
                    out[target].append({
                        "hypothesis": "H5", "dataset": study.cfg["dataset"], "method": name,
                        "setting": f"k={k},order={order}", "metric": "failure_score", "value": float(values[r]),
                        "seed": study.cfg["seeds"][i] if len(by_seed) > 1 else None,
                        "unit": run.run_id, "cluster": run.task_id, "outcome": not run.success,
                        "split": "val" if "rehearsal" in target else f"fold{study.fold_of[r]}",
                        "config_hash": hashes.get(method), "git_commit": study.commit,
                        "collapsed": bool(files[i][void]) if files else False})
    for target, rows in out.items():
        assert all(np.isfinite(r["value"]) for r in rows)
        (study.out / target).write_text("".join(json.dumps(r) + "\n" for r in rows))


def mean_table(study, values):
    """Sums and counts per task, so that a table's ratio and bootstrap give the mean over runs."""
    names, code = np.unique(study.tasks, return_inverse=True)
    return m.PairTable(names.tolist(), np.bincount(code, values), np.bincount(code).astype(float))


def tied_pairs(study, scores):
    groups = {}
    for s, y, t in zip(scores, study.failed, study.tasks):
        groups.setdefault(t, ([], []))[int(y)].append(s)
    return sum(not (a > b or a < b) for good, bad in groups.values() for a in good for b in bad)


def same_prefix(study, k):
    """Share of pairs whose runs have the same agents and action types in the first k steps."""
    groups = {}
    for steps, y, t in zip(study.steps, study.failed, study.tasks):
        groups.setdefault(t, ([], []))[int(y)].append([(s["agent"], s["action_type"]) for s in steps[:k]])
    pairs = [a == b for good, bad in groups.values() for a in good for b in bad]
    return float(np.mean(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["embed", "time", "search", "final", "analyse"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "monitor" / "dev.yaml")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    started = time.time()
    globals()[f"stage_{args.stage}"](Study(args.config))
    print(f"{args.stage} finished in {time.time() - started:.0f} s", flush=True)
