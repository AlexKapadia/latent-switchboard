"""Run the testbed pilot: python scripts/run_testbed.py --config configs/testbed_pilot.yaml

Finished runs are kept, so an interrupted pilot continues where it stopped. Use --out to write a
fresh copy elsewhere, --phases to run some phases only, --report-only to rebuild the tables.
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testbed.report import pilot_report  # noqa: E402
from testbed.runner import run_phase  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--phases", nargs="*")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.out or ROOT / cfg["out"]
    for phase in cfg["phases"]:
        if not args.report_only and (not args.phases or phase["name"] in args.phases):
            run_phase(cfg, phase, out)
    text = pilot_report(cfg, out)
    (out / "tables.md").write_text(text)
    print(text)
