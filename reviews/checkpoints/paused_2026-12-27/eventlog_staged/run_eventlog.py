"""Event-log study. Development stages, in order:

    python scripts/run_eventlog.py prepare
    python scripts/run_eventlog.py timing
    python scripts/run_eventlog.py search
    python scripts/run_eventlog.py select
    python scripts/run_eventlog.py final
    python scripts/run_eventlog.py process      # next activity and remaining time
    python scripts/run_eventlog.py tables

All of them see training and validation cases only and write to runs/dev_eventlog/. Finished runs
are skipped, so a stage can be restarted. The confirmatory stage reads the test split and needs
--confirmatory and a configuration under configs/final/.
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy and torch load, here and in the workers

import argparse
import json
import multiprocessing
import random
import re
import signal
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import t as student_t

from eventjepa import eventlog_experiment as ex
from eventjepa.pipeline import append_jsonl, git_commit
from eventjepa.pretrain import JEPA_VARIANTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/dev_eventlog"
CONFIGS = ROOT / "configs/eventlog"
TEXT_METHODS = ("random_encoder_probe", "supervised_scratch", "jepa_probe", "masked_probe", "next_event_probe", "byol_probe")
TRANSFER_METHODS = ("jepa_probe", "masked_probe", "next_event_probe", "byol_probe")


PROCESS_TASKS = ("next_activity", "remaining_time")
PROCESS_METHODS = ("majority", "last_activity", "logreg_agg", "gbt_agg", "random_encoder_probe", "supervised_scratch",
                   "jepa_probe", "masked_probe", "next_event_probe", "byol_probe")


def protocol():
    return yaml.safe_load((CONFIGS / "protocol.yaml").read_text())


def training_for(source, method, fraction=None):
    """Settings of the source log, with only the block that the method uses."""
    p = protocol()
    settings = {k: {**v, **p.get("overrides", {}).get(source, {}).get(k, {})} for k, v in p["training"].items()}
    if method in ex.PRETRAINED:
        return {"pretrain": settings["pretrain"]}
    if method != "supervised_scratch":
        return {}
    extra = p.get("overrides", {}).get(source, {}).get("supervised_by_fraction", {}).get(f"{fraction:g}", {})
    return {"supervised": {**settings["supervised"], **extra}}


def arms(logs):
    """(log, source, input, method) for every arm."""
    for log in logs:
        for method in ex.METHODS:
            yield log, log, "ids", method
    pair = protocol()["transfer"]
    if pair["target"] in logs:
        for method in TEXT_METHODS:
            yield pair["target"], pair["target"], "text", method
        for method in TRANSFER_METHODS:
            yield pair["target"], pair["source"], "text", method


def make_job(arm, stage, config_id, cfg, seed, fractions, tasks="outcome"):
    log, source, variant, method = arm
    return {"log": log, "source": source, "input": variant, "method": method, "tasks": tasks, "stage": stage, "config_id": config_id,
            "cfg": cfg, "seed": seed, "fractions": list(fractions), "training": training_for(source, method, fractions[0])}


def search_jobs(logs):
    jobs = []
    for arm in arms(logs):
        if arm[3] in ex.CLASSICAL:
            continue
        for i, cfg in enumerate(yaml.safe_load((CONFIGS / f"search/{arm[3]}.yaml").read_text())["configurations"]):
            for f in ex.LABEL_FRACTIONS if arm[3] == "supervised_scratch" else (ex.SEARCH_FRACTION,):
                jobs.append(make_job(arm, "search", i, cfg, 0, [f]))
    return jobs


def selected_path(arm):
    log, source, variant, method = arm
    prefix = "" if variant == "ids" else "text_" if source == log else f"transfer_from_{source}_"
    return CONFIGS / f"selected/{log}/{prefix}{method}.yaml"


def final_jobs(logs, tasks="outcome", fractions=ex.LABEL_FRACTIONS, variants=("ids", "text")):
    jobs = []
    for arm in arms(logs):
        if arm[2] not in variants:
            continue
        spec = yaml.safe_load(selected_path(arm).read_text())
        for seed in ex.SEEDS:
            for f in fractions:
                key = f"{f:g}"
                cfg = spec["config"][key] if spec["config_per_fraction"] else spec["config"]
                config_id = spec["config_id"][key] if spec["config_per_fraction"] else spec["config_id"]
                jobs.append(make_job(arm, "final", config_id, cfg, seed, [f], tasks))
    # largest label fraction last; one job per encoder first, so that the others reload it
    return sorted(jobs, key=lambda j: j["fractions"][0])


def cost(job):
    """Rough relative cost, to start long jobs first."""
    if not job["cfg"]:
        return 0
    n = 1 if job["source"] == "bpic2012" else 3
    if job["method"] == "random_encoder_probe":
        n = 0.1
    if job["method"] == "supervised_scratch":
        n *= job["fractions"][0]
    return n * job["cfg"]["depth"] * (job["cfg"]["width"] + 32)


def machine_is_busy(limits):
    """Why no new run should start now, or None. The laptop is shared and other work goes first
    (STATE.md): load average, free memory and swap must all leave room."""
    load = os.getloadavg()[0]
    if load > limits["max_load"]:
        return f"load {load:.1f}"
    free = int(re.search(r"free percentage: (\d+)", subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout)[1])
    if free < limits["min_free_memory_percent"]:
        return f"free memory {free}%"
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    total, used = (float(re.search(rf"{k} = ([\d.]+)M", swap)[1]) for k in ("total", "used"))
    if total and used / total > limits["max_swap_share"]:
        return f"swap {used:.0f} of {total:.0f} MB"
    return None


def work(args):
    job, commit = args
    limits = protocol()["machine"]
    os.nice(max(0, limits["nice"] - os.nice(0)))
    while reason := machine_is_busy(limits):
        with (OUT / "waiting.log").open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} worker {os.getpid()} waits: {reason}\n")
        time.sleep(random.uniform(15, 45))
    start = time.time()
    try:
        return job, *ex.run_job(ROOT, job, commit), None, time.time() - start
    except Exception:
        return job, [], [], traceback.format_exc(), time.time() - start


def execute(jobs, workers, by_cost=True):
    path = OUT / "results.jsonl"
    done = {json.loads(line)["job"] for line in path.open()} if path.exists() else set()
    todo = [j for j in jobs if ex.job_key(j) not in done]
    if by_cost:
        todo.sort(key=cost, reverse=True)
    commit, start, failed = git_commit(ROOT), time.time(), 0
    print(f"{len(jobs)} jobs, {len(todo)} to run, {workers} workers, commit {commit}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that the pool ends its workers
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=20) as pool:
        for n, (job, rows, details, error, seconds) in enumerate(
            pool.imap_unordered(work, ((j, commit) for j in todo)), 1
        ):
            name = f"{job['log']}<-{job['source']} {job['input']} {job['method']} cfg={job['config_id']} seed={job['seed']} f={job['fractions']}"
            if error:
                failed += 1
                append_jsonl(OUT / "failures.jsonl", [{"job": job, "error": error}])
                print(f"[{n}/{len(todo)}] FAILED {name}\n{error}", flush=True)
                continue
            append_jsonl(path, rows)
            append_jsonl(OUT / "details.jsonl", details)
            score = [round(r["value"], 4) for r in rows if r["metric"] == "score"]
            r = details[-1]["record"]
            print(f"[{n}/{len(todo)}] {(time.time() - start) / 60:.1f} min  {name} score={score} epochs={r.get('epochs')} "
                  f"void={r.get('void')} {seconds:.0f}s", flush=True)
    print(f"finished in {(time.time() - start) / 60:.1f} min, {failed} failed", flush=True)


def write_search():
    for method in ex.OWN_SPACE:
        path = CONFIGS / f"search/{method}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {"method": method, "seed": ex.SEARCH_SEED, "configurations": ex.sample_configs(method)}
        path.write_text(yaml.safe_dump(body, sort_keys=False, default_flow_style=None))


def select(logs):
    """Best validation score per arm, from the search rows. Void runs are not eligible."""
    rows = [json.loads(line) for line in (OUT / "results.jsonl").open()]
    wanted = {ex.job_key(j) for j in search_jobs(logs)}
    score = defaultdict(dict)
    for r in rows:
        if r["job"] in wanted and r["metric"] == "selection_score":
            void = r["collapsed"] is True or r["value"] is None
            score[r["dataset"], r["source"], r["input"], r["method"], f"{r['labels']:g}"][r["config_id"]] = (
                -np.inf if void else r["value"])
    for arm in arms(logs):
        method = arm[3]
        per_fraction = method == "supervised_scratch"
        spec = {"log": arm[0], "source": arm[1], "input": arm[2], "tasks": "outcome", "loader": protocol()["logs"][arm[0]]["loader"],
                "method": method, "config_per_fraction": per_fraction}
        if method in ex.CLASSICAL:
            spec |= {"config": None, "config_id": None}  # small grids, chosen inside each fit
        else:
            configs = yaml.safe_load((CONFIGS / f"search/{method}.yaml").read_text())["configurations"]
            best = {}
            for f in (f"{x:g}" for x in (ex.LABEL_FRACTIONS if per_fraction else (ex.SEARCH_FRACTION,))):
                s = score[(*arm, f)]
                if len(s) != len(configs):
                    raise SystemExit(f"{arm} at {f}: {len(s)} of {len(configs)} search runs present")
                best[f] = max(sorted(s), key=s.get)  # ties go to the lower number
                if s[best[f]] == -np.inf:
                    raise SystemExit(f"{arm} at {f}: every configuration is void")
            if per_fraction:
                spec |= {"config": {f: configs[i] for f, i in best.items()}, "config_id": best,
                         "selection_score": {f: score[(*arm, f)][i] for f, i in best.items()}}
            else:
                (f, i), = best.items()
                spec |= {"config": configs[i], "config_id": i, "selection_score": score[(*arm, f)][i]}
        spec["training"] = training_for(arm[1], method, 1.0) if not per_fraction else {
            f"{f:g}": training_for(arm[1], method, f) for f in ex.LABEL_FRACTIONS}
        spec |= {"seeds": list(ex.SEEDS), "label_fractions": list(ex.LABEL_FRACTIONS),
                 "prefix_limit": ex.get_study(ROOT, arm[0], arm[2]).max_len}
        path = selected_path(arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        print(path.relative_to(ROOT), spec["config_id"], spec.get("selection_score"))


def timing(workers):
    """One epoch of configuration 1 (small) of every arm, and of JEPA at each encoder size."""
    jobs = []
    for arm in arms(protocol()["primary"]):
        path = CONFIGS / f"search/{arm[3]}.yaml"
        cfg = yaml.safe_load(path.read_text())["configurations"][1] if path.exists() else None
        sizes = [(w, d) for w in (32, 64, 128) for d in (2, 4)] if arm[2:] == ("ids", "jepa_probe") else [None]
        for size in sizes:
            c = {**cfg, "width": size[0], "depth": size[1]} if size else cfg
            f = [1.0] if arm[3] in (*ex.CLASSICAL, "supervised_scratch") else [ex.SEARCH_FRACTION]
            job = make_job(arm, "timing", 1, c, 0, f)
            for block in job["training"].values():
                block["max_epochs"] = 1
            jobs.append(job)
    execute(jobs, workers)


DIAGNOSTIC_METHODS = ("jepa_probe", "masked_probe", "next_event_probe", "byol_probe")
CONTROLS = ("jepa_random_predictor", "jepa_shuffled_target", "regulariser_only", "jepa_sigreg")
LEARNED_TARGETS = ("jepa_probe", "byol_probe")  # normalising the loss means something only here


def diagnostic_jobs():
    """After the selection, and with no influence on it. Selected configurations, 1% and 10% labels.

    stop_check: both primary logs, seeds 0 to 2, with the stop decided on the prediction loss over
    the target variance, and with a fixed number of epochs equal to the cap. The controls get the
    fixed number: their validation loss can be lowest after one epoch, which would handicap them.
    length_check: BPI 2017, seed 0, four times the epochs, with the pre-registered stop and, where
    it applies, the normalised one."""
    jobs = []

    def add(log, method, stage, seed, times, stop):
        arm = (log, log, "ids", method)
        spec = yaml.safe_load(selected_path(arm).read_text())
        for f in (0.01, 0.1):
            job = make_job(arm, stage, spec["config_id"], spec["config"], seed, [f])
            job["training"]["pretrain"]["max_epochs"] *= times
            if stop != "loss":
                job["training"]["pretrain"]["stop"] = stop
            jobs.append(job)

    for log in ("bpic2012", "bpic2017"):
        for method in (*DIAGNOSTIC_METHODS, *CONTROLS):
            for seed in (0, 1, 2):
                for stop in ("normalised", "fixed") if method in LEARNED_TARGETS else ("fixed",):
                    add(log, method, "stop_check", seed, 1, stop)
    for method in (*DIAGNOSTIC_METHODS, "regulariser_only"):
        for stop in ("loss", "normalised") if method in LEARNED_TARGETS else ("loss",):
            add("bpic2017", method, "length_check", 0, 4, stop)
    return jobs


def search_order():
    """Search jobs in the order in which their results were written, once each."""
    order = {}
    for line in (OUT / "details.jsonl").open():
        d = json.loads(line)
        if d["stage"] == "search":
            order.setdefault(d["job"], d)
    return list(order.values())


def verify(logs):
    """Rerun finished search runs under the code as it is now, without their saved encoders, and
    compare every score. Fixed rule: in run order, the first JEPA, the first control, the first BYOL.
    Exit status 1 if any score differs."""
    jobs = {ex.job_key(j): j for j in search_jobs(logs)}
    saved = defaultdict(dict)
    for line in (OUT / "results.jsonl").open():
        r = json.loads(line)
        if r["stage"] == "search":
            saved[r["job"]][r["setting"], r["metric"]] = r["value"]
    fresh = OUT / f"reproduction/{time.strftime('%Y%m%d-%H%M%S')}"
    (fresh / "runs/dev_eventlog").mkdir(parents=True)
    (fresh / "runs/dev_eventlog/cache").symlink_to(OUT / "cache")
    report = []
    for kind, methods in (("JEPA", ("jepa_probe",)), ("control", CONTROLS), ("BYOL", ("byol_probe",))):
        first = next(d for d in search_order() if d["method"] in methods)
        while machine_is_busy(protocol()["machine"]):
            time.sleep(30)
        rows, details = ex.run_job(fresh, jobs[first["job"]], git_commit(ROOT))
        new = {(r["setting"], r["metric"]): r["value"] for r in rows}
        old = saved[first["job"]]
        models = [torch.load(root / f"runs/dev_eventlog/models/{first['record']['model']}.pt", weights_only=True)["state"]
                  for root in (ROOT, fresh)]
        gap = max(abs(new[k] - old[k]) if None not in (new[k], old[k]) else float(new[k] is not old[k]) for k in old)
        report.append({
            "kind": kind, "job": first["job"], "log": first["dataset"], "source": first["source"], "input": first["input"],
            "method": first["method"], "config_id": first["config_id"],
            "score_before": old["labels=0.1,task=mean", "score"], "score_now": new["labels=0.1,task=mean", "score"],
            "largest_difference_of_any_metric": gap, "same_metrics": set(new) == set(old),
            "identical_encoder": all(torch.equal(models[0][k], models[1][k]) for k in models[0]),
        })
        print(report[-1], flush=True)
    ok = all(r["largest_difference_of_any_metric"] == 0 and r["same_metrics"] for r in report)
    (OUT / "reproduction.json").write_text(json.dumps({"all_identical": ok, "runs": report}, indent=1))
    print("all scores reproduced exactly" if ok else "NOT REPRODUCED", flush=True)
    raise SystemExit(0 if ok else 1)


def stopping_table(rows):
    """Where and why pretraining stopped, for every JEPA and control run of the search and the seeds."""
    epochs = defaultdict(dict)
    about = {}
    for line in (OUT / "train_log.jsonl").open():
        r = json.loads(line)
        epochs[r["model"]][r["epoch"]] = r
        about[r["model"]] = r
    stages = defaultdict(set)
    for line in (OUT / "details.jsonl").open():
        d = json.loads(line)
        if "model" in d["record"]:
            stages[d["record"]["model"]].add((d["stage"], d["config_id"], d["record"]["best_epoch"]))
    body, summary = [], defaultdict(list)
    for model, seen in stages.items():
        kept = [x for x in seen if x[0] in ("search", "final")]
        r = about.get(model)
        if not kept or r is None or ex.OBJECTIVE_OF[r["method"]] not in JEPA_VARIANTS:
            continue
        cap = training_for(r["source"], r["method"])["pretrain"]["max_epochs"]
        last = epochs[model][max(epochs[model])]
        best = epochs[model][kept[0][2]]
        rule = "epoch cap" if len(epochs[model]) >= cap else "early stopping"
        summary[r["source"], r["input"], r["method"]].append((rule, last["epoch"] + 1, best["epoch"] + 1))
        stage = "search" if any(x[0] == "search" for x in kept) else "seed"
        body.append([r["source"], r["input"], r["method"], stage, kept[0][1], r["seed"], last["epoch"] + 1, rule, best["epoch"] + 1,
                     *(f"{e[k]:.2f}" for e in (last, best) for k in ("embedding_std_mean", "participation_ratio"))])
    short = [[*key, len(v), sum(x[0] == "early stopping" for x in v), sum(x[0] == "epoch cap" for x in v),
              f"{np.median([x[1] for x in v]):g}", f"{np.median([x[2] for x in v]):g}"] for key, v in sorted(summary.items())]
    return (markdown(["pretraining log", "input", "arm", "runs", "stopped early", "reached the cap", "median epochs run",
                      "median epoch kept"], short) + "\n\n" +
            markdown(["pretraining log", "input", "arm", "stage", "config", "seed", "epochs run", "stopped by", "epoch kept",
                      "mean SD at stop", "participation ratio at stop", "mean SD, kept epoch", "participation ratio, kept epoch"],
                     sorted(body, key=str)))


def markdown(header, body):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *("| " + " | ".join(map(str, row)) + " |" for row in body)])


def spread(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    return "none" if not len(v) else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def paired(ours, other):
    """Mean difference over common seeds, its 95% t-interval, and the reading on validation data."""
    seeds = sorted(set(ours) & set(other))
    d = np.array([ours[s] - other[s] for s in seeds])
    if len(d) < 2:
        return "none", "too few seeds"
    half = student_t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    reading = "leads" if d.mean() > half else "trails" if d.mean() < -half else "ties"
    return f"{d.mean():+.3f} [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]", reading


def write_tables(logs):
    """Markdown tables of everything in runs/dev_eventlog, to runs/dev_eventlog/tables.md."""
    rows = [json.loads(line) for line in (OUT / "results.jsonl").open()]
    details = [json.loads(line) for line in (OUT / "details.jsonl").open()]
    search_keys = {ex.job_key(j) for j in search_jobs(logs)}
    final_keys = {ex.job_key(j) for j in final_jobs(logs)}
    record = {(d["job"], d["labels"]): d for d in details}
    fractions = list(ex.LABEL_FRACTIONS)
    scores = defaultdict(dict)  # (arm, tasks, task, metric, fraction) -> seed -> value
    void = defaultdict(set)
    for r in rows:
        if r["stage"] != "final" or (r["tasks"] == "outcome" and r["job"] not in final_keys):
            continue
        arm = (r["dataset"], r["source"], r["input"], r["method"])
        task = r["setting"].split("task=")[1]
        if r["collapsed"]:
            void[arm].add(r["seed"])
        else:
            scores[arm, r["tasks"], task, r["metric"], r["labels"]][r["seed"]] = r["value"]
    out = []
    groups = [(log, "ids", [a for a in arms(logs) if a[0] == log and a[2] == "ids"]) for log in logs]
    groups += [(log, "text", [a for a in arms(logs) if a[0] == log and a[2] == "text"]) for log in logs]
    label = {a: a[3] if a[0] == a[1] else f"{a[3]} (from {a[1]})" for _, _, g in groups for a in g}
    for log, variant, group in groups:
        if not group:
            continue
        out.append(f"### {log}, input `{variant}`: weighted prefix AUC on validation, mean over the three outcomes, mean ± SD over seeds\n")
        out.append(markdown(["Arm", *(f"{f:.0%}" for f in fractions), "void seeds"], [
            [label[a], *(spread(scores[a, "outcome", "mean", "score", f].values()) for f in fractions), len(void[a])]
            for a in group]) + "\n")
        tasks = sorted({k[2] for k in scores if k[0] in group and k[1] == "outcome" and k[2] != "mean"})
        out.append(f"### {log}, input `{variant}`: by outcome\n")
        out.append(markdown(["Arm", *(f"{t} {f:.0%}" for t in tasks for f in fractions)], [
            [label[a], *(spread(scores[a, "outcome", t, "weighted_prefix_auc", f].values()) for t in tasks for f in fractions)]
            for a in group]) + "\n")
        for ours in [a for a in group if a[3] == "jepa_probe"]:
            out.append(f"### {log}, input `{variant}`: `{label[ours]}` minus each arm, paired over seeds, 95% t-interval\n")
            body = []
            for a in group:
                if a != ours:
                    cells = [paired(scores[ours, "outcome", "mean", "score", f], scores[a, "outcome", "mean", "score", f]) for f in fractions]
                    body.append([label[a], *(f"{c[0]} {c[1]}" for c in cells)])
            out.append(markdown(["Comparator", *(f"{f:.0%}" for f in fractions)], body) + "\n")
    for task, metrics in (("next_activity", ("accuracy", "macro_f1")), ("remaining_time", ("mae_days",))):
        for log in logs:
            group = [a for a in arms([log]) if a[2] == "ids" and any(k[0] == a and k[1] == task for k in scores)]
            if not group:
                continue
            present = sorted({k[4] for k in scores if k[0] in group and k[1] == task})
            out.append(f"### {log}: {task} (extra development table)\n")
            out.append(markdown(["Arm", *(f"{m} {f:.0%}" for m in metrics for f in present)], [
                [label[a], *(spread(scores[a, task, task, m, f].values()) for m in metrics for f in present)] for a in group]) + "\n")
    out.append("### Diagnostic, outside the pre-registered search: where pretraining stopped (JEPA and controls)\n")
    out.append("Epochs are counted from 1. The encoder used is that of the kept epoch, not of the last one.\n")
    out.append(stopping_table(rows) + "\n")
    extra = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["stage"] in ("stop_check", "length_check") and r["metric"] == "score":
            d = record[r["job"], r["labels"]]
            extra[r["stage"]][r["dataset"], r["method"], r["labels"], d["stop"]][r["seed"]] = (r["value"], d["record"])
    for stage, title in (("stop_check", "other stopping rules, seeds 0 to 2"), ("length_check", "four times the epochs, seed 0")):
        if not extra[stage]:
            continue
        out.append(f"### Diagnostic, outside the pre-registered search: {title}\n")
        body = []
        for (log, method, f, stop), found in sorted(extra[stage].items()):
            base = scores[(log, log, "ids", method), "outcome", "mean", "score", f]
            v = {s: x[0] for s, x in found.items()}
            body.append([log, method, f"{f:.0%}", stop, spread([base[s] for s in v if s in base]), spread(v.values()), paired(v, base)[0],
                         "/".join(str(x[1]["best_epoch"] + 1) for _, x in sorted(found.items())),
                         "/".join(str(x[1]["epochs"]) for _, x in sorted(found.items())),
                         "/".join(f"{x[1]['at_best']['participation_ratio']:.1f}" for _, x in sorted(found.items()))])
        out.append(markdown(["log", "arm", "labels", "rule here", "AUC as selected, same seeds", "AUC under this rule", "difference",
                             "epoch kept", "epochs run", "participation ratio"], body) + "\n")
    fixed = extra["stop_check"]
    if any(k[3] == "fixed" for k in fixed):
        out.append("### `jepa_probe` minus its controls under both stopping rules, seeds 0 to 2, 95% t-interval\n")
        out.append("Pre-registered rule: the epoch with the lowest validation loss is kept. Fixed: every run trains to the cap and "
                   "keeps the last epoch, so no control is held at an early epoch.\n")
        body = []
        for log in logs:
            for control in CONTROLS:
                for f in (0.01, 0.1):
                    cells = []
                    for name in ("loss", "fixed"):
                        mine, other = (({s: v for s, v in scores[(log, log, "ids", m), "outcome", "mean", "score", f].items() if s < 3}
                                        if name == "loss" else {s: x[0] for s, x in fixed[log, m, f, "fixed"].items()})
                                       for m in ("jepa_probe", control))
                        cells.append(" ".join(paired(mine, other)))
                    body.append([log, control, f"{f:.0%}", *cells])
        out.append(markdown(["log", "control", "labels", "pre-registered rule", "fixed epochs"], body) + "\n")
    out.append("### Embedding diagnostics of the final runs (validation cases, best epoch, range over seeds)\n")
    body = []
    for a in arms(logs):
        if a[3] not in ex.PRETRAINED:
            continue
        found = {d["seed"]: d["record"] for d in details if d["job"] in final_keys
                 and (d["dataset"], d["source"], d["input"], d["method"]) == a}
        if found:
            def span(key, inner=True):
                v = [(r["at_best"] if inner else r)[key] for r in found.values()]
                return f"{min(v):.2f} to {max(v):.2f}" if inner else f"{min(v)} to {max(v)}"
            body.append([" / ".join((a[0], a[2], label[a])), *(span(k) for k in (
                "embedding_std_min", "embedding_std_mean", "embedding_std_within_position", "participation_ratio")),
                span("best_epoch", False), span("epochs", False)])
    out.append(markdown(["Arm", "min SD", "mean SD", "mean SD within position", "participation ratio", "best epoch", "epochs run"], body) + "\n")
    out.append("### Search: every configuration (seed 0)\n")
    found = defaultdict(dict)
    for r in rows:
        if r["job"] in search_keys and r["metric"] in ("score", "selection_score"):
            key = (r["dataset"], r["source"], r["input"], r["method"], r["labels"])
            found[key].setdefault(r["config_id"], {"job": r["job"], "void": r["collapsed"]})[r["metric"]] = r["value"]
    for (*arm, f), table in sorted(found.items()):
        path = selected_path(tuple(arm))
        spec = yaml.safe_load(path.read_text()) if path.exists() else {"config_id": None}
        chosen = spec["config_id"][f"{f:g}"] if isinstance(spec["config_id"], dict) else spec["config_id"]
        out.append(f"**{arm[0]}, input `{arm[2]}`, `{label[tuple(arm)]}`, selection at {f:.0%} labels**\n")
        body = []
        for i, c in sorted(table.items()):
            d = record[c["job"], f]
            cfg = ", ".join(f"{k} {v}" for k, v in d["cfg"].items() if k != "heads")
            number = [f"{c[m]:.4f}" if c[m] is not None else "undefined" for m in ("selection_score", "score")]
            body.append([f"{i}{' (selected)' if i == chosen else ''}", cfg, *number, d["record"].get("best_epoch", ""),
                         d["record"].get("epochs", ""), "void" if c["void"] else ""])
        out.append(markdown(["#", "configuration", "selection AUC", "AUC on all validation cases", "best epoch", "epochs", ""], body) + "\n")
    one_class = [r for r in rows if r["metric"] == "one_class_tasks" and r["value"]]
    undefined = [r for r in rows if r["metric"] == "undefined_tasks" and r["value"]]
    search_void = {(r["dataset"], r["source"], r["input"], r["method"], r["config_id"]) for r in rows if r["job"] in search_keys and r["collapsed"]}
    out.append("### Counts\n")
    out.append(markdown(["Quantity", "Value"], [
        ["search runs", len({r["job"] for r in rows if r["job"] in search_keys})],
        ["void search configurations", f"{len(search_void)}: {sorted(search_void)}"],
        ["void final seeds", {str(k): sorted(v) for k, v in void.items() if v}],
        ["runs in which the labelled cases had one class for some task", len(one_class)],
        ["runs with an undefined AUC for some task", len(undefined)],
        ["one-thread hours in search and final runs", round(sum(
            d["wall_seconds"] - (d["record"]["pretrain_seconds"] if d["record"].get("reloaded") else 0)
            for d in details if d["stage"] in ("search", "final")) / 3600, 1)],
    ]) + "\n")
    (OUT / "tables.md").write_text("\n".join(out))
    print(f"wrote {OUT / 'tables.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "timing", "search", "select", "final", "process", "length", "verify", "tables", "confirmatory"])
    parser.add_argument("--logs", nargs="+", help="default: the primary logs")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.1], help="process stage only")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--confirmatory", action="store_true", help="allow reading the test split")
    args = parser.parse_args()
    args.logs = args.logs or protocol()["primary"]
    workers = min(args.workers or protocol()["workers"], 8)
    if args.stage == "prepare":
        write_search()
        pair = protocol()["transfer"].values()
        ex.prepare_studies({n: protocol()["logs"][n] for n in args.logs}, ROOT, pair if set(pair) <= set(args.logs) else None)
    elif args.stage == "timing":
        timing(workers)
    elif args.stage == "search":
        execute(search_jobs(args.logs), workers)
    elif args.stage == "select":
        select(args.logs)
    elif args.stage == "final":
        execute(final_jobs(args.logs), workers, by_cost=False)
    elif args.stage == "process":
        jobs = [j for t in PROCESS_TASKS for j in final_jobs(args.logs, t, args.fractions, ("ids",))]
        # three seeds: these are extra development tables, outside the brief's main budget
        execute([j for j in jobs if j["method"] in PROCESS_METHODS and j["seed"] < 3], workers, by_cost=False)
    elif args.stage == "verify":
        os.nice(protocol()["machine"]["nice"])
        verify(args.logs)
    elif args.stage == "length":
        execute(diagnostic_jobs(), workers, by_cost=False)
    elif args.stage == "tables":
        write_tables(args.logs)
    else:
        rows = ex.run_confirmatory(ROOT, args.config, args.confirmatory)
        print(f"{len(rows)} rows appended to results/results_eventlog.jsonl")
