"""Ceiling check: what share of time and tokens does the LLM supervisor's routing step take?

    sh testbed/serve.sh > runs/ollama_server.log 2>&1 &
    uv run python scripts/ceiling_check.py --config configs/testbed_ceiling.yaml

Runs `llm_supervisor` only, on train templates, two repeats, into a new dated folder, and prints
the table. Run it on a quiet machine on mains power. --report FOLDER re-reads an earlier check.
"""

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testbed.analysis import fairness, load  # noqa: E402
from testbed.report import ceiling_text  # noqa: E402
from testbed.runner import machine_state, run_phase  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/testbed_ceiling.yaml")
    parser.add_argument("--tasks", type=int, help="override the number of tasks")
    parser.add_argument("--resume", type=Path, help="continue in this folder")
    parser.add_argument("--report", type=Path, help="only report on this folder")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    phase = cfg["phases"][0]
    if args.tasks:
        phase["tasks"] = args.tasks
    out = args.report or args.resume or ROOT / cfg["out"] / time.strftime("%Y%m%d-%H%M%S")
    if not args.report:
        print(machine_state(), flush=True)
        run_phase(cfg, phase, out)
    df = load(out / phase["name"])
    print(f"\n{ceiling_text(df)}\n\nCache and load:\n\n{fairness(df)}\n\nLogs: {out}")
