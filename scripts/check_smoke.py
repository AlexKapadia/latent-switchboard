"""Check the smoke results and print a table of method against AUC.

Every check applies to each seed and setting separately, not to the mean. It does not
check that JEPA beats any baseline.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from eventjepa.pipeline import METHODS, ROW_FIELDS, SHUFFLED, config_hash, setting_name

ROOT = Path(__file__).resolve().parents[1]


def check(cfg: dict, rows: list[dict]) -> list[str]:
    """Return a list of failures, empty when the smoke test passed."""
    failures = []
    if any(set(ROW_FIELDS) - set(r) for r in rows):
        return ["a row lacks required fields"]
    if any(r["config_hash"] != config_hash(cfg) for r in rows):
        failures.append("rows come from a different configuration")
    aucs = {(r["method"], r["setting"], r["seed"]): r for r in rows if r["metric"] == "auc"}
    for setting in settings(cfg):
        for seed in cfg["seeds"]:
            for method in (*METHODS, SHUFFLED):
                where = f"{method}, {setting}, seed {seed}"
                row = aucs.get((method, setting, seed))
                if row is None or row["value"] is None:
                    failures.append(f"no AUC for {where}")
                    continue
                if method in ("jepa_probe", SHUFFLED) and row["collapsed"] is not False:
                    failures.append(f"collapsed: {where}")
                if method == "jepa_probe" and not row["value"] > 0.6:
                    failures.append(f"AUC {row['value']:.3f} is not above 0.6: {where}")
                if method == SHUFFLED and not abs(row["value"] - 0.5) <= 0.1:
                    failures.append(f"AUC {row['value']:.3f} is not within 0.1 of 0.5: {where}")
    return failures


def settings(cfg: dict) -> list[str]:
    e = cfg["eval"]
    return [setting_name(k, f) for k in e["prefix_lengths"] for f in e["label_fractions"]]


def table(cfg: dict, rows: list[dict]) -> str:
    names = settings(cfg)
    lines = [f"Test AUC, mean (min to max) over {len(cfg['seeds'])} seeds, synthetic data"]
    lines.append(f"{'method':<28}" + "".join(f"{n:>26}" for n in names))
    for method in (*METHODS, SHUFFLED):
        cells = []
        for n in names:
            v = [r["value"] for r in rows if (r["method"], r["setting"], r["metric"]) == (method, n, "auc")]
            v = [x for x in v if x is not None]
            cells.append(f"{np.mean(v):.3f} ({min(v):.3f} to {max(v):.3f})" if v else "missing")
        lines.append(f"{method:<28}" + "".join(f"{c:>26}" for c in cells))
    return "\n".join(lines)


if __name__ == "__main__":
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    path = ROOT / cfg["results_path"]
    if not path.exists():
        sys.exit(f"smoke check FAILED: {path} does not exist")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    print(table(cfg, rows))
    failures = check(cfg, rows)
    if failures:
        sys.exit("smoke check FAILED:\n  " + "\n  ".join(failures))
    print("smoke check passed")
