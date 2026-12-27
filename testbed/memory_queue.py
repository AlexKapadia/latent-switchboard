"""Run pilot phases one at a time, each only when the laptop has room for its models.

    uv run python -m testbed.memory_queue --config configs/testbed_pilot.yaml \
        --phases main_large choice_qwen4b choice_qwen2b [--after main_small]

Before a phase, this unloads idle models, then requires (a) enough available memory for the phase's
models plus a margin and (b) swap that is not growing. The first phase in the list that fits is run.
If none fits, it waits and checks again, without a time limit. Every check, wait and phase is logged
with memory figures in <out>/memory_queue.log, and memory is sampled once a minute throughout.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from testbed.llm import Ollama
from testbed.runner import ROOT

# Measured (9B at 32k) or server-predicted (Gemma) footprint in GB; others are file size plus 1.2.
NEED_GB = {"qwen3.5:9b-q4_K_M": 7.8, "gemma4:12b-it-q4_K_M": 7.6, "qwen3.5:4b-q4_K_M": 4.5, "qwen3.5:2b-q4_K_M": 3.2}
MARGIN_GB = 1.0
SWAP_GROWTH_MB = 100  # over SWAP_WINDOW_S
SWAP_WINDOW_S = 30
WAIT_S = 180


def _out(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout


def parse_available_gb(vm_stat: str) -> float:
    """Free, inactive, speculative and purgeable pages: memory a new process can get."""
    page = int(re.search(r"page size of (\d+)", vm_stat).group(1))
    pages = sum(int(re.search(rf"Pages {k}:\s+(\d+)", vm_stat).group(1))
                for k in ("free", "inactive", "speculative", "purgeable"))
    return pages * page / 2**30


def parse_swap_mb(text: str) -> float:
    return float(re.search(r"used = ([\d.]+)M", text).group(1))


def available_gb() -> float:
    return parse_available_gb(_out("vm_stat"))


def swap_mb() -> float:
    return parse_swap_mb(_out("sysctl", "-n", "vm.swapusage"))


def server_mb() -> list[int]:
    """Physical footprint of each model process."""
    sizes = []
    for pid in _out("pgrep", "-x", "llama-server").split():
        found = re.search(r"phys_footprint:\s+([\d.]+) (\w+)", _out("footprint", "-p", pid))
        if found:
            sizes.append(int(float(found.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}.get(found.group(2), 0)))
    return sizes


def models_of(phase: dict) -> set[str]:
    return {phase["worker"], *phase.get("router_models", {}).values()}


def need_gb(phase: dict) -> float:
    return sum(NEED_GB[m] for m in models_of(phase)) + MARGIN_GB


def pick(pending: list[dict], available: float, growth_mb: float) -> dict | None:
    """First phase that fits, or None when memory is short or swap is growing."""
    if growth_mb > SWAP_GROWTH_MB:
        return None
    return next((p for p in pending if need_gb(p) <= available), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phases", nargs="+", required=True)
    parser.add_argument("--after", help="first wait until this phase is complete, then stop the runner that did it")
    parser.add_argument("--runner-pid", type=int, help="process to stop once --after is complete")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = ROOT / cfg["out"]
    by_name = {p["name"]: p for p in cfg["phases"]}
    log_file = (out / "memory_queue.log").open("a")
    lock = threading.Lock()

    def log(text: str) -> None:
        with lock:
            log_file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
            log_file.flush()

    def sample() -> None:
        while True:
            try:
                swapins = re.search(r"Swapins:\s+(\d+)", _out("vm_stat"))
                log(f"SAMPLE available={available_gb():.1f}GB swap={swap_mb():.0f}MB "
                    f"swapins={swapins.group(1) if swapins else '?'} server_MB={server_mb()}")
            except Exception as exc:  # sampling must never stop the queue
                log(f"SAMPLE failed: {exc}")
            time.sleep(60)

    threading.Thread(target=sample, daemon=True).start()

    if args.after:
        arms = by_name[args.after]["arms"]
        total = by_name[args.after]["tasks"] * sum(map(len, arms.values()))
        path = out / args.after / "runs.jsonl"
        while not path.exists() or sum(1 for _ in path.open()) < total:
            if args.runner_pid and not _out("ps", "-p", str(args.runner_pid), "-o", "pid=").strip():
                raise SystemExit(f"runner {args.runner_pid} died before {args.after} was complete")
            time.sleep(1)
        time.sleep(1)  # let it write the end-of-phase file
        if args.runner_pid:
            subprocess.run(["kill", str(args.runner_pid)])
        log(f"{args.after} complete ({total} runs); runner stopped before the next phase")

    llm = Ollama(cfg["serving"]["host"])
    pending = [by_name[n] for n in args.phases]
    failures: dict[str, int] = {}
    while pending:
        for m in llm.loaded():
            llm.unload(m["name"])
        before = swap_mb()
        time.sleep(SWAP_WINDOW_S)
        available, growth = available_gb(), swap_mb() - before
        figures = f"available={available:.1f}GB swap={swap_mb():.0f}MB growth={growth:+.0f}MB/{SWAP_WINDOW_S}s"
        phase = pick(pending, available, growth)
        if phase is None:
            wants = ", ".join(f"{p['name']}>={need_gb(p):.1f}GB" for p in pending)
            log(f"WAIT {figures}; needed: {wants}")
            time.sleep(WAIT_S)
            continue
        name = phase["name"]
        for tag in sorted(models_of(phase) - set(llm.installed())):
            log(f"PULL {tag}")
            subprocess.run(["ollama", "pull", tag], capture_output=True, timeout=3600)
            log(f"PULLED {tag}: {llm.installed().get(tag, {}).get('digest', 'missing')}")
        log(f"START {name} {figures} needs={need_gb(phase):.1f}GB")
        with (out / "run.log").open("a") as run_log:
            code = subprocess.run([sys.executable, "scripts/run_testbed.py", "--config", str(args.config),
                                   "--phases", name], cwd=ROOT, stdout=run_log, stderr=subprocess.STDOUT).returncode
        log(f"END {name} exit={code} available={available_gb():.1f}GB swap={swap_mb():.0f}MB")
        if code == 0:
            pending.remove(phase)
            continue
        # Most likely the server refused to hold both models: wait and try again.
        failures[name] = failures.get(name, 0) + 1
        if failures[name] >= 20:
            log(f"GIVE UP {name}: {failures[name]} failed starts, see run.log")
            pending.remove(phase)
        time.sleep(WAIT_S)
    log("QUEUE DONE")


if __name__ == "__main__":
    main()
