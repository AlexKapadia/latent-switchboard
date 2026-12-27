"""Runs phases of (task, router condition, repeat) in a fixed interleaved order and logs them.

Order inside a phase: the tasks are shuffled once and the arms (condition, repeat) once; pass p
gives task i the arm (i + p) mod n_arms. Neighbouring runs therefore cycle through all arms, so
drift, heat and other load hit every arm alike. Before each run the prompt cache of every loaded
model is overwritten, so no run starts from prompts that an earlier run processed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Any

from testbed import prompts
from testbed.llm import ModelSpec, Ollama
from testbed.make_splits import load_split
from testbed.schema import validate_run
from testbed.system import Limits, System
from testbed.workbench import COMMIT, GROUND_TRUTH, Task, load_tasks

ROOT = Path(__file__).resolve().parents[1]


def sample_tasks(n: int, seed: int, offset: int = 0) -> list[Task]:
    """Train tasks only: one per template per round, both levels shuffled; slice [offset, offset+n)."""
    split = load_split()
    rng = random.Random(seed)
    groups: dict[str, list[Task]] = {}
    for task in load_tasks():
        if split[task.task_group] == "train":
            groups.setdefault(task.task_group, []).append(task)
    for group in sorted(groups):
        rng.shuffle(groups[group])
    order: list[Task] = []
    for r in range(max(len(g) for g in groups.values())):
        names = sorted(groups)
        rng.shuffle(names)
        order += [groups[g][r] for g in names if r < len(groups[g])]
    if offset + n > len(order):
        raise ValueError("not enough train tasks")
    return order[offset : offset + n]


def schedule(tasks: list[Task], arms: list[tuple[str, int]], seed: int) -> list[tuple[Task, str, int]]:
    rng = random.Random(seed)
    tasks, arms = list(tasks), list(arms)
    rng.shuffle(tasks)
    rng.shuffle(arms)
    return [(t, *arms[(i + p) % len(arms)]) for p in range(len(arms)) for i, t in enumerate(tasks)]


def source_revision() -> str:
    """Outer commit plus a hash of the sources that decide what a run does (not the reports)."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    digest = hashlib.sha256()
    for path in [*(ROOT / "testbed" / f"{n}.py" for n in ("llm", "prompts", "system", "workbench")),
                 ROOT / "src/eventjepa/router.py"]:
        digest.update(path.read_bytes())
    return f"{head or 'no-commit'}+testbed.{digest.hexdigest()[:12]}"


def _sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def machine_state() -> dict[str, Any]:
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "loadavg": os.getloadavg(),
            "power": _sh("pmset", "-g", "batt").splitlines()[:1], "thermal": _sh("pmset", "-g", "therm").splitlines()}


def spec(cfg: dict[str, Any], phase: dict[str, Any], tag: str, role: str) -> ModelSpec:
    """The worker model keeps one context length in both roles, or the server would reload it."""
    s = cfg["serving"]
    key = "num_ctx_worker" if tag == phase["worker"] else "num_ctx_router"
    num_ctx = phase.get(key, s["num_ctx"])
    return ModelSpec(tag=tag, num_ctx=num_ctx, num_predict=s[f"num_predict_{role}"],
                     temperature=s["temperature"], seed=s["seed"], think=cfg["models"][tag].get("think"))


def prepare(llm: Ollama, specs: list[ModelSpec]) -> list[dict[str, Any]]:
    """Leave exactly the needed models loaded and warm. Returns what the server reports."""
    wanted = {s.tag for s in specs}
    for m in llm.loaded():
        if m["name"] not in wanted:
            llm.unload(m["name"])
    for s in specs:
        reply = llm.chat(s, [{"role": "user", "content": "Reply with the word ready."}])
        print(f"warm-up {s.tag}: load {reply.info['load_s']:.1f}s", flush=True)
    keep = ("name", "digest", "size", "size_vram", "context_length", "details")
    resident = [{k: m.get(k) for k in keep} for m in llm.loaded()]
    if {m["name"] for m in resident} != wanted:
        raise RuntimeError(f"models not resident together: wanted {wanted}, have {[m['name'] for m in resident]}")
    return resident


def run_phase(cfg: dict[str, Any], phase: dict[str, Any], out: Path) -> Path:
    """Run one phase, resuming after the runs already in its folder."""
    folder = out / phase["name"]
    folder.mkdir(parents=True, exist_ok=True)
    arms = [(c, r) for c, reps in phase["arms"].items() for r in reps]
    tasks = sample_tasks(phase["tasks"], cfg["seed"], phase.get("offset", 0))
    plan = schedule(tasks, arms, cfg["seed"])
    runs_path = folder / "runs.jsonl"
    done = {json.loads(line)["run_id"] for line in runs_path.open()} if runs_path.exists() else set()
    if len(done) == len(plan):
        print(f"[{phase['name']}] complete ({len(done)} runs)", flush=True)
        return folder

    llm = Ollama(cfg["serving"]["host"])
    worker = spec(cfg, phase, phase["worker"], "worker")
    router_tags = {"llm_supervisor": phase["worker"], **phase.get("router_models", {})}
    routers = {c: spec(cfg, phase, router_tags[c], "router") for c, _ in arms if c.startswith("llm_supervisor")}
    extra = [s for t, s in {r.tag: r for r in routers.values()}.items() if t != worker.tag]
    resident = prepare(llm, [worker, *extra])
    system = System(llm, worker, Limits(**cfg["limits"]), routers)
    revision = source_revision()
    manifest = {
        "phase": phase, "seed": cfg["seed"], "serving": cfg["serving"], "limits": cfg["limits"],
        "worker": worker.__dict__, "routers": {k: v.__dict__ for k, v in routers.items()},
        "ollama": llm.version(), "resident_models": resident, "source_revision": revision,
        "workbench_commit": COMMIT, "ground_truth": GROUND_TRUTH, "worker_hashes": prompts.worker_hashes(),
        "platform": platform.platform(), "machine_at_start": machine_state(), "resumed_after": len(done),
        "tasks": [t.task_id for t in tasks],
    }
    with (folder / "manifest.jsonl").open("a") as handle:
        handle.write(json.dumps(manifest) + "\n")

    base = cfg["serving"]["seed"]
    began = time.time()
    with (folder / "steps.jsonl").open("a") as f_steps, (folder / "details.jsonl").open("a") as f_detail, \
            runs_path.open("a") as f_runs:
        for k, (task, condition, repeat) in enumerate(plan):
            run_id = f"{phase['name']}.{condition}.{task.task_id}.r{repeat}"
            if run_id in done:
                continue
            for s in (worker, *extra):  # untimed: every run starts from a cold prompt cache
                llm.flush(s)
            started = time.time()
            steps, run, detail = system.run(task, condition, run_id, repeat, base, revision)
            validate_run(steps, run)
            detail |= {"order": k, "started": started, "loadavg": os.getloadavg()[0]}
            f_steps.writelines(json.dumps(s) + "\n" for s in steps)
            f_detail.write(json.dumps(detail) + "\n")
            f_steps.flush(), f_detail.flush()
            f_runs.write(json.dumps(run) + "\n")  # last, so a run counts only once it is fully logged
            f_runs.flush()
            print(f"[{phase['name']} {k + 1}/{len(plan)}] {condition} {task.task_id} ok={run['success']} "
                  f"wall={run['wall_seconds']:.1f} routing={run['routing_seconds']:.1f} "
                  f"route={'>'.join(d[:4] for d in detail['route'])} errors={len(detail['errors'])} "
                  f"elapsed={(time.time() - began) / 60:.1f}min", flush=True)
    (folder / "machine_at_end.json").write_text(json.dumps(
        {**machine_state(), "resident_models": [m["name"] for m in llm.loaded()]}) + "\n")
    return folder
