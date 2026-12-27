"""Write testbed/splits.json: 40/10/50 train/validation/test over templates, stratified.

One shuffle with random.Random(20261227) over the sorted template identifiers; each stratum is
then cut in shuffled order. Sizes use the largest-remainder rule (ties go to test).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from testbed.workbench import COMMIT, load_tasks, template_hashes

SEED = 20261227
FRACTIONS = {"test": 0.5, "train": 0.4, "validation": 0.1}
PATH = Path(__file__).resolve().parent / "splits.json"


def sizes(n: int) -> dict[str, int]:
    exact = {k: n * f for k, f in FRACTIONS.items()}
    out = {k: int(v + 1e-9) for k, v in exact.items()}
    by_remainder = sorted(FRACTIONS, key=lambda k: -round(exact[k] - out[k], 9))
    for k in by_remainder[: n - sum(out.values())]:
        out[k] += 1
    return out


def build() -> dict[str, str]:
    stratum = {}
    for t in load_tasks():
        stratum[t.task_group] = "multi" if len(t.domains) > 1 else "single"
    order = sorted(stratum)
    random.Random(SEED).shuffle(order)
    assignment: dict[str, str] = {}
    for kind in ("single", "multi"):
        members = [g for g in order if stratum[g] == kind]
        n = sizes(len(members))
        labels = ["train"] * n["train"] + ["validation"] * n["validation"] + ["test"] * n["test"]
        assignment |= dict(zip(members, labels, strict=True))
    return dict(sorted(assignment.items()))


def main() -> None:
    hashes = template_hashes()
    payload = {
        "seed": SEED, "fractions": FRACTIONS, "workbench_commit": COMMIT,
        "procedure": __doc__.strip(),
        "assignment": build(),
        "template_sha256": dict(sorted(hashes.items())),
    }
    PATH.write_text(json.dumps(payload, indent=1) + "\n")


def load_split() -> dict[str, str]:
    return json.loads(PATH.read_text())["assignment"]


if __name__ == "__main__":
    main()
