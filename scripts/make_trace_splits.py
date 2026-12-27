"""Split MAADBench-Full rooms into train, validation and test for the H5 study.

Rooms that share a clue problem are linked and always stay on one side, so no clue problem
occurs on two sides. One linked set holds 85 of the 100 livecodebench rooms; it cannot be
divided, and it goes to the test split. The other linked sets are shuffled per clue domain
with a fixed seed and dealt out: gsm-hard sets go to test until 30 rooms are there, then to
validation until 12 rooms are there, the rest to training; of the remaining livecodebench
sets, validation is filled to 3 rooms and the rest go to training.

The script reads room identifiers and clue-problem identifiers only. It reads no outcome.
Usage: uv run python scripts/make_trace_splits.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "processed" / "traces" / "maadbench" / "runs.jsonl"
OUT = ROOT / "configs" / "splits" / "maadbench.json"
SEED = 20261227
TEST_GSM_ROOMS = 30
VAL_ROOMS = {"gsm-hard": 12, "livecodebench": 3}


def linked_sets(room_problems: dict[str, set[str]]) -> list[list[str]]:
    parent = {room: room for room in room_problems}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first: dict[str, str] = {}
    for room in sorted(room_problems):
        for problem in sorted(room_problems[room]):
            if problem in first:
                parent[find(room)] = find(first[problem])
            else:
                first[problem] = room
    sets = defaultdict(list)
    for room in sorted(room_problems):
        sets[find(room)].append(room)
    return sorted(sets.values())


def main() -> None:
    room_problems: dict[str, set[str]] = defaultdict(set)
    with RUNS.open() as f:
        for line in f:
            run = json.loads(line)
            room_problems[run["task_group"]].update(json.loads(run["notes"])["clue_problem_ids"])
    sets = linked_sets(room_problems)
    giant = max(sets, key=len)
    split = {"train": [], "val": [], "test": list(giant)}
    rng = random.Random(SEED)
    for domain in ("gsm-hard", "livecodebench"):
        rest = [s for s in sets if s is not giant and s[0].split("/")[1] == domain]
        rng.shuffle(rest)
        test_rooms = val_rooms = 0
        for rooms in rest:
            if domain == "gsm-hard" and test_rooms < TEST_GSM_ROOMS:
                split["test"] += rooms
                test_rooms += len(rooms)
            elif val_rooms < VAL_ROOMS[domain]:
                split["val"] += rooms
                val_rooms += len(rooms)
            else:
                split["train"] += rooms
    sides = defaultdict(set)
    for part, rooms in split.items():
        for room in rooms:
            for problem in room_problems[room]:
                sides[problem].add(part)
    assert all(len(parts) == 1 for parts in sides.values()), "a clue problem is on two sides"
    assert sum(len(v) for v in split.values()) == len(room_problems)
    out = {
        "dataset": "maadbench",
        "unit": "room (task_group); rooms linked by a shared clue problem stay together",
        "seed": SEED,
        "linked_sets": len(sets),
        "largest_linked_set_rooms": len(giant),
        "counts": {
            part: {d: sum(r.split("/")[1] == d for r in rooms) for d in ("gsm-hard", "livecodebench")}
            for part, rooms in split.items()
        },
        **{part: sorted(rooms) for part, rooms in split.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"]))


if __name__ == "__main__":
    main()
