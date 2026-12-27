"""Why does the JEPA score trail the simpler comparator? Diagnosis on development rooms only.

Usage: uv run python scripts/diagnose_monitor.py STAGE
  length   both selected configurations, 200 epochs without early stopping, 3 seeds, 5 folds
  data     25% and 50% of the successful training runs, same number of optimiser steps
  search   all 24 searched configurations at the length chosen by held-out loss, and two EMA rates
  analyse  tables for reports/dev_monitor_diagnosis.md
Each job writes one file under runs/dev_monitor/diagnosis/jobs and is skipped if the file exists.
Jobs run at low priority in 3 single-thread processes; every batch waits for a quiet machine.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from run_monitor import ROOT, Study, configs, select
from sklearn.linear_model import Ridge

from eventjepa import monitor as m

CONFIG = ROOT / "configs" / "monitor" / "dev.yaml"
OUT = ROOT / "runs" / "dev_monitor" / "diagnosis"
LENGTHS, SEEDS, K = (10, 25, 50, 100, 200), (0, 1, 2), 3
WORKERS, BATCH, MAX_LOAD = 3, 9, 12.0
RULES = ("normalised", "skill")
STUDY = None


# --- machine rule ---------------------------------------------------------------------------------


def swap_mb() -> float:
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"used = ([\d.]+)M", text).group(1))


def wait_for_room():
    while True:
        before = swap_mb()
        time.sleep(15)
        load, growth = os.getloadavg()[0], swap_mb() - before
        fine = load <= MAX_LOAD and growth < 50
        print(f"{time.strftime('%H:%M:%S')} load {load:.1f}, swap {before + growth:.0f} MB ({growth:+.0f})",
              "start" if fine else "wait", flush=True)
        if fine:
            return
        time.sleep(120)


# --- one training job -------------------------------------------------------------------------------


def start_worker():
    global STUDY
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:  # inherited when started with `nice -n 15`
        os.setpriority(os.PRIO_PROCESS, 0, 15)
    STUDY = Study(CONFIG)
    torch.set_num_threads(1)
    STUDY.load_features()


def job_path(job) -> Path:
    name = f"{job['kind']}_{m.config_hash(job['model'])}_s{job['seed']}_f{job['fold']}_d{job['share']}"
    return OUT / "jobs" / f"{name}.npz"


@torch.no_grad()
def predictor_quality(monitor, train, held) -> dict:
    """Held-out squared error divided by target variance: the predictor against trivial ones."""
    def flat(f):
        _, pred, target, mask = monitor.transitions(f)
        current = (f.text if monitor.target is None else monitor.target(f))[:, :-1]
        position = torch.arange(mask.shape[1]).expand_as(mask)
        return [x[mask] for x in (pred, target, current, position, f.agent[:, 1:])]

    out = {}
    for name, cut in (("all", 32), ("prefix", K)):
        _, seen, _, at, agent = flat(train.first(cut))
        pred, target, current, held_at, held_agent = flat(held.first(cut))
        role = seen.mean(0).expand_as(target).clone()
        for key in set(zip(held_at.tolist(), held_agent.tolist())):
            same = (at == key[0]) & (agent == key[1])
            if same.any():
                role[(held_at == key[0]) & (held_agent == key[1])] = seen[same].mean(0)
        variance = target.var(0).mean()
        for rule, guess in (("predictor", pred), ("copy", current), ("mean", seen.mean(0)), ("role_mean", role)):
            out[f"{name}_{rule}"] = float(((guess - target) ** 2).mean() / variance)
    return out


def run_job(job):
    start, study = time.time(), STUDY
    _, train_idx, inner, ev = study.folds[job["fold"]]
    good = study.good(train_idx)
    full_steps = math.ceil(len(good) / study.cfg["training"]["batch_size"])
    if job["share"] < 1:  # nested subsets of runs, same number of optimiser steps
        order = np.random.default_rng([job["seed"], job["fold"], 5]).permutation(good)
        good = np.sort(order[: round(job["share"] * len(good))])
    steps = math.ceil(len(good) / study.cfg["training"]["batch_size"])
    epochs = {round(n * full_steps / steps): n for n in job["lengths"]}
    train, held, f = (study.features.take(i) for i in (good, study.good(inner), ev))
    out, states, quality = {"rows": ev, "n_train": len(good)}, {}, {}

    def on_epoch(monitor, record):
        n = epochs.get(record["epoch"] + 1)
        if n is None:
            return
        for name, v in m.score_definitions(monitor, train, f, K).items():
            fill = m.score_definitions(monitor, train, train, K)[name].mean()
            out[f"{name}@{n}"] = np.where(np.isnan(v), fill, v)
        errors = monitor.errors(f)
        for k in (2, 4):
            out[f"mse_k{k}@{n}"] = m.fill_missing(m.prefix_mean(errors, k), m.prefix_mean(monitor.errors(train), k))
        quality[n] = predictor_quality(monitor, train, held)
        if job["keep"]:
            states[n] = copy.deepcopy(monitor.state_dict())

    training = study.cfg["training"] | {"epochs": max(epochs), "patience": 10**9, "stop_on": "normalised"}
    _, history = m.fit_monitor(job["kind"], train, held, job["model"], training, job["seed"], on_epoch)
    out["history"] = json.dumps(history)
    out["quality"] = json.dumps(quality)
    out["epoch_of"] = json.dumps({n: e for e, n in epochs.items()})
    out["seconds"] = time.time() - start
    path = job_path(job)
    if states:
        torch.save(states, path.with_suffix(".pt"))
    np.savez(path, **out)
    return f"{path.stem} {out['seconds']:.0f}s"


def run_all(jobs):
    (OUT / "jobs").mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not job_path(j).exists()]
    print(len(jobs), "jobs,", len(todo), "to run", flush=True)
    wait_for_room()
    with ProcessPoolExecutor(WORKERS, get_context("spawn"), start_worker) as pool:
        for i in range(0, len(todo), BATCH):
            if i:
                wait_for_room()
            for line in pool.map(run_job, todo[i : i + BATCH]):
                print(line, flush=True)


def jobs_for(kind, model, seeds, lengths, share=1.0, keep=False):
    return [{"kind": kind, "model": model, "seed": s, "fold": f, "share": share, "lengths": list(lengths),
             "keep": keep} for s in seeds for f in range(5)]


# --- reading the jobs --------------------------------------------------------------------------------


class Results:
    def __init__(self, study, kind, model, seeds=SEEDS, share=1.0):
        self.study, self.files = study, {}
        for job in jobs_for(kind, model, seeds, (), share):
            self.files[job["seed"], job["fold"]] = dict(np.load(job_path(job)))
        self.seeds = seeds

    def scores(self, name, length):
        """One out-of-fold score vector per seed."""
        out = []
        for s in self.seeds:
            v = np.full(len(self.study.runs), np.nan)
            for f in range(5):
                v[self.files[s, f]["rows"]] = self.files[s, f][f"{name}@{length}"]
            out.append(v)
        return out

    def table(self, name, length, keep=None):
        return m.average_tables([self.study.table(v, keep) for v in self.scores(name, length)])

    def at(self, length, field):
        """Mean over seeds and folds of a history field at a training length."""
        values = []
        for d in self.files.values():
            epoch = json.loads(str(d["epoch_of"]))[str(length)]
            values.append(json.loads(str(d["history"]))[epoch - 1][field])
        return float(np.mean(values))

    def quality(self, length):
        q = [json.loads(str(d["quality"]))[str(length)] for d in self.files.values()]
        return {key: float(np.mean([x[key] for x in q])) for key in q[0]}

    def best_length(self, rule="normalised", lengths=LENGTHS):
        """``normalised``: lowest held-out loss divided by target variance. ``skill``: lowest held-out
        loss relative to guessing the mean target for the position and next agent. The second was
        added because JEPA's targets change during training: early targets are mostly position and
        role, which makes the first rule favour short training. Neither reads an outcome."""
        if rule == "normalised":
            return min(lengths, key=lambda n: self.at(n, "held_normalised"))
        return min(lengths, key=lambda n: self.quality(n)["all_predictor"] / self.quality(n)["all_role_mean"])


def selected(study):
    _, ours, theirs = select(study)
    return {"jepa": ours["config"], "next_embedding": theirs["config"]}


def chosen_lengths(study):
    """{rule: {kind: epochs}}, from the held-out loss of successful runs."""
    res = {kind: Results(study, kind, model) for kind, model in selected(study).items()}
    return {rule: {kind: x.best_length(rule) for kind, x in res.items()} for rule in RULES}


def wanted_lengths(best, kind):
    return sorted({best[rule][kind] for rule in RULES})


# --- stages --------------------------------------------------------------------------------------------


def stage_length(study):
    run_all([j for kind, model in selected(study).items() for j in jobs_for(kind, model, SEEDS, LENGTHS, keep=True)])


def stage_data(study):
    best, jobs = chosen_lengths(study), []
    for kind, model in selected(study).items():
        lengths = [n for n in LENGTHS if n <= max(wanted_lengths(best, kind))]
        for share in (0.25, 0.5):
            jobs += jobs_for(kind, model, SEEDS, lengths, share)
    print("lengths", best, flush=True)
    run_all(jobs)


def stage_search(study):
    best, chosen, jobs = chosen_lengths(study), selected(study), []
    for kind in chosen:
        for model in configs(study, kind):
            if model != chosen[kind]:
                jobs += jobs_for(kind, model, (0,), wanted_lengths(best, kind))
    for tau in (0.9, 0.999):
        jobs += jobs_for("jepa", chosen["jepa"] | {"tau": tau}, SEEDS, wanted_lengths(best, "jepa"))
    print("lengths", best, flush=True)
    run_all(jobs)


def fold_values(study, scores_by_seed):
    """Within-task AUROC per fold, seeds averaged."""
    return [m.average_tables([study.table(v, study.fold_of == f) for v in scores_by_seed]) for f in range(5)]


def leave_fold_out(options: dict):
    """Each fold is scored with the option that is best on the other folds' pairs. ``options``
    maps a name to its five fold tables. Returns the combined table and the picks."""
    parts, picks = [], []
    for f in range(5):
        def elsewhere(name):
            rest = [t for i, t in enumerate(options[name]) if i != f]
            return sum(t.wins.sum() for t in rest) / sum(t.pairs.sum() for t in rest)
        picks.append(max(options, key=elsewhere))
        parts.append(options[picks[-1]][f])
    order = np.argsort([t for p in parts for t in p.tasks])
    return m.PairTable([[t for p in parts for t in p.tasks][i] for i in order],
                       np.concatenate([p.wins for p in parts])[order],
                       np.concatenate([p.pairs for p in parts])[order]), picks


@torch.no_grad()
def latent_probes(study, model, lengths):
    """Step 4: linear recovery of the next step's text embedding from its target embedding, and
    the supervised probe on state embeddings. R squared is on the held-out fold."""
    grid, out = study.cfg["probe_c"], {}
    training, dim = study.cfg["training"], study.features.text.shape[-1]
    room_scores = {}

    def rsq(train_x, train_y, x, y, tasks):
        fit = Ridge(alpha=1.0).fit(train_x, train_y)
        guess = fit.predict(x)
        total = ((y - y.mean(0)) ** 2).sum()
        within = 1 - ((y - guess) ** 2).sum() / total
        # the same after subtracting the task mean at the same position from both sides
        _, code = np.unique(tasks, return_inverse=True)
        n = np.bincount(code)[:, None]

        def centred(a):
            sums = np.zeros((len(n), a.shape[1]))
            np.add.at(sums, code, a)
            return a - (sums / n)[code]
        cy, cg = centred(y), centred(guess)
        return within, 1 - ((cy - cg) ** 2).sum() / (cy**2).sum()

    def steps(f, z, idx):
        """Second and third steps, the targets of the scored transitions."""
        z, x, rows, at = z[:, 1:K], f.text[:, 1:K], np.asarray(idx), f.mask()[:, 1:K]
        tasks = np.array([[f"{study.tasks[r]}#{t}" for t in range(at.shape[1])] for r in rows])
        role = torch.nn.functional.one_hot(f.agent[:, 1:K] * 8 + f.action[:, 1:K]).float()
        return z[at].numpy(), x[at].numpy(), tasks[at.numpy()], f.agent[:, 1:K][at], f.action[:, 1:K][at], role

    def roles(agent, action):
        return torch.nn.functional.one_hot(agent * 8 + action, 48).float().numpy()

    def encoders(seed, fold):
        path = job_path(jobs_for("jepa", model, (seed,), ())[fold]).with_suffix(".pt")
        saved = torch.load(path, weights_only=True)
        torch.manual_seed(seed)
        fresh = m.Monitor("jepa", study.features.n_agents, study.features.n_actions, dim, model["width"],
                          model["depth"], training["heads"], model["dropout"], training["predictor_hidden"],
                          training["max_steps"]).eval()
        yield "untrained encoder", fresh
        for n in lengths:
            trained = copy.deepcopy(fresh)
            trained.load_state_dict(saved[n])
            yield f"JEPA, {n} epochs", trained.eval()

    r2 = {}
    for seed in SEEDS:
        for fold, (_, train_idx, inner, ev) in enumerate(study.folds):
            both = np.r_[train_idx, inner]
            ftrain, feval = (study.features.take(i).first(K) for i in (both, ev))
            y, is_inner = study.failed[both].astype(int), np.isin(both, inner)
            for name, monitor in encoders(seed, fold):
                zt, ze = monitor.target(ftrain), monitor.target(feval)
                a, b, ta, ga, ca, _ = steps(ftrain, zt, both)
                c, d, td, ge, ce, _ = steps(feval, ze, ev)
                r2.setdefault(name, []).append(rsq(a, b, c, d, td))
                if seed == 0 and name == "untrained encoder":
                    r2.setdefault("agent and action type only", []).append(rsq(roles(ga, ca), b, roles(ge, ce), d, td))
                    centre = b.mean(0)
                    axes = np.linalg.svd(b - centre, full_matrices=False)[2][: model["width"]].T
                    r2.setdefault(f"{model['width']} principal components of the text", []).append(
                        rsq((b - centre) @ axes, b, (d - centre) @ axes, d, td))
                for which, encoder in (("state", monitor.encoder), ("target", monitor.target)):
                    # reuse the reference probe: its input is the mean over the first k "texts"
                    swap = [m.Features(q.agent, q.action, encoder(q), q.lengths, q.n_agents, q.n_actions)
                            for q in (ftrain, feval)]
                    p, _ = m.supervised_probe(swap[0], y, is_inner, swap[1], K, grid)
                    room_scores.setdefault((name, which), {}).setdefault(seed, np.full(len(study.runs), np.nan))[ev] = p
            if seed == 0:
                p, _ = m.supervised_probe(ftrain, y, is_inner, feval, K, grid)
                room_scores.setdefault(("mean text embedding", "reference"), {}).setdefault(
                    0, np.full(len(study.runs), np.nan))[ev] = p
    out["r2"] = {k: [float(x) for x in np.mean(v, axis=0)] for k, v in r2.items()}
    tables = {k: m.average_tables([study.table(s) for s in v.values()]) for k, v in room_scores.items()}
    reference = tables["mean text embedding", "reference"]
    out["probe"] = {f"{k[0]} ({k[1]})": entry(study, t, reference) for k, t in tables.items()}
    return out


def room(task):
    return task.rsplit("/", 2)[0]


def entry(study, table, minus=None):
    out = {"auroc": table.auroc, "ci": study.interval(table), "ci_room": study.interval(table, cluster=room)}
    if minus is not None:
        out |= {"difference": table.auroc - minus.auroc, "difference_ci": study.interval(table, minus),
                "difference_ci_room": study.interval(table, minus, room)}
    return out


def under_rule(study, models, res, best, rule):
    """Steps 3, 5 and 6 at the training lengths of one rule."""
    out = {"lengths": best, "comparison": {}}
    out["scores"], options = {}, {}
    for kind, r in res.items():
        folds = {name: fold_values(study, r.scores(name, best[kind])) for name in m.SCORES}
        options[kind] = folds
        ranks = np.array([[-folds[n][f].auroc for n in m.SCORES] for f in range(5)])
        ranks = np.apply_along_axis(lambda x: m_rank(x), 1, ranks)
        n = len(m.SCORES)
        out["scores"][kind] = {name: entry(study, r.table(name, best[kind]), r.table("mse", best[kind])) | {
            "folds": [t.auroc for t in folds[name]], "ranks": ranks[:, i].tolist()} for i, name in enumerate(m.SCORES)}
        out["scores"][f"{kind},kendall_w"] = float(12 * ((ranks.sum(0) - 5 * (n + 1) / 2) ** 2).sum()
                                                   / (25 * (n**3 - n)))
    comparison = {"same length rule, mse": [res[x].table("mse", best[x]) for x in ("jepa", "next_embedding")]}
    for name in m.SCORES[1:]:
        comparison[f"same length rule, {name}"] = [res[x].table(name, best[x]) for x in ("jepa", "next_embedding")]
    picks = {x: leave_fold_out(options[x]) for x in options}
    comparison["same length rule, score picked on the other folds"] = [picks[x][0] for x in ("jepa", "next_embedding")]
    out["picks"] = {x: picks[x][1] for x in picks}
    timed_out = np.array([r.timed_out for r in study.runs])
    comparison["same length rule, mse, without timed-out runs"] = [
        res[x].table("mse", best[x], ~timed_out) for x in ("jepa", "next_embedding")]
    out["comparison"] = {name: {"jepa": entry(study, a), "comparator": entry(study, b), "gap": entry(study, a, b)}
                         for name, (a, b) in comparison.items()}

    out["data"] = {}
    for kind, model in models.items():
        full = res[kind].table("mse", best[kind])
        for share in (0.25, 0.5, 1.0):
            r = res[kind] if share == 1 else Results(study, kind, model, share=share)
            n = r.best_length(rule, [x for x in LENGTHS if x <= best[kind]])
            t = r.table("mse", n)
            out["data"][f"{kind},{share}"] = entry(study, t) | {
                "runs": float(np.mean([int(d["n_train"]) for d in r.files.values()])), "length": n,
                "held_normalised": r.at(n, "held_normalised"), "same_length_auroc": r.table("mse", best[kind]).auroc,
                "seeds": [study.table(v).auroc for v in r.scores("mse", n)],
                "full_minus_this": [full.auroc - t.auroc, study.interval(full, t)]}

    out["search"], tables = {}, {}
    for kind in models:
        for i, model in enumerate(configs(study, kind)):
            r = Results(study, kind, model, seeds=(0,))
            tables[kind, i] = {name: fold_values(study, r.scores(name, best[kind])) for name in m.SCORES}
            picked, _ = leave_fold_out(tables[kind, i])
            out["search"][f"{kind},{i}"] = {
                "config": model, "hash": m.config_hash(model), "mse": r.table("mse", best[kind]).auroc,
                "picked": picked.auroc, "held_normalised": r.at(best[kind], "held_normalised"),
                **{name: r.table(name, best[kind]).auroc for name in m.SCORES[1:]}}
    for column in ("mse", "picked"):
        ours = [v[column] for k, v in out["search"].items() if k.startswith("jepa,")]
        worst = min(v[column] for k, v in out["search"].items() if k.startswith("next_embedding,"))
        out[f"overtake_{column}"] = {"worst_comparator": worst, "jepa_above": int(sum(x > worst for x in ours))}
    # configuration (and score) picked on the other folds, for both methods, seed 0
    for label, names in (("configuration", ("mse",)), ("configuration and score", m.SCORES)):
        a, b = (leave_fold_out({(i, n): tables[kind, i][n] for i in range(12) for n in names})[0]
                for kind in ("jepa", "next_embedding"))
        out["comparison"][f"same length rule, {label} picked on the other folds, seed 0"] = {
            "jepa": entry(study, a), "comparator": entry(study, b), "gap": entry(study, a, b)}
    out["ema"] = {}
    for tau in (0.9, models["jepa"]["tau"], 0.999):
        r = Results(study, "jepa", models["jepa"] | {"tau": tau})
        out["ema"][tau] = entry(study, r.table("mse", best["jepa"]), res["jepa"].table("mse", best["jepa"])) | {
            "held_normalised": r.at(best["jepa"], "held_normalised"),
            "std": r.at(best["jepa"], "embedding_std_mean"), "pr": r.at(best["jepa"], "participation_ratio"),
            "quality": r.quality(best["jepa"])}
    return out


def stage_analyse(study):
    study.load_features()
    torch.set_num_threads(3)
    models = selected(study)
    res = {kind: Results(study, kind, model) for kind, model in models.items()}
    lengths = chosen_lengths(study)
    out = {"best_length": lengths, "length": {}, "quality": {}, "rules": {}}
    for kind, r in res.items():
        for n in LENGTHS:
            out["length"][f"{kind},{n}"] = {
                field: r.at(n, field) for field in ("train_prediction", "held_prediction", "held_normalised",
                                                    "embedding_std_mean", "participation_ratio")
            } | entry(study, r.table("mse", n)) | {
                "seeds": [study.table(v).auroc for v in r.scores("mse", n)],
                "k2": r.table("mse_k2", n).auroc, "k4": r.table("mse_k4", n).auroc}
            out["quality"][f"{kind},{n}"] = r.quality(n)
        out["length"][f"{kind},lowest_std"] = min(
            h["embedding_std_mean"] for d in r.files.values() for h in json.loads(str(d["history"])))
        curves = [[h["held_normalised"] for h in json.loads(str(d["history"]))] for d in r.files.values()]
        out["length"][f"{kind},best_epoch"] = sorted(int(np.argmin(c)) + 1 for c in curves)
    # Share of the target encoder that is still its random initialisation, tau ** optimiser steps.
    steps = [math.ceil(len(study.good(f[1])) / study.cfg["training"]["batch_size"]) for f in study.folds]
    out["initial_share_in_target"] = {n: float(np.mean([models["jepa"]["tau"] ** (n * s) for s in steps]))
                                      for n in (5, *LENGTHS)}
    out["steps_per_epoch"] = steps

    for rule in RULES:
        out["rules"][rule] = under_rule(study, models, res, lengths[rule], rule)
    out["latent"] = latent_probes(study, models["jepa"], sorted({10, 200, *wanted_lengths(lengths, "jepa")}))

    done = [np.load(p) for p in (OUT / "jobs").glob("*.npz")]
    out["fits"], out["fit_seconds"] = len(done), float(sum(d["seconds"] for d in done))
    void = [h["collapsed"] for d in done for h in json.loads(str(d["history"]))]
    out["void_epochs"] = int(sum(void))
    (OUT / "diagnosis.json").write_text(json.dumps(out, indent=1))


def m_rank(x):
    from scipy.stats import rankdata
    return rankdata(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["length", "data", "search", "analyse"])
    args = parser.parse_args()
    began = time.time()
    globals()[f"stage_{args.stage}"](Study(CONFIG))
    print(f"{args.stage} finished in {time.time() - began:.0f} s", flush=True)
