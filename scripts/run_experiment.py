"""Run one experiment: python scripts/run_experiment.py --config configs/smoke.yaml"""

import argparse
from pathlib import Path

import yaml

from eventjepa.pipeline import run

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(parser.parse_args().config.read_text())
    rows = run(cfg, ROOT)
    print(f"{len(rows)} rows appended to {cfg['results_path']}")
