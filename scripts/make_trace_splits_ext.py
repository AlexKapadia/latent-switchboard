"""Write the split files for the extended agent-side data.

    uv run python scripts/make_trace_splits_ext.py

``configs/splits/swe_openhands.json``: repositories, 50% train, 15% validation, 35% test. One
shuffle with random.Random(20261227) over the sorted repository names, cut in that order. Only
the columns ``repo`` and ``instance_id`` are read from the parquet file; no outcome is.

``configs/splits/bfcl_multi_turn.json``: base conversations (the number at the end of ``id``,
shared by all four variants), 40% train, 10% validation, 50% test, stratified by one against
several involved classes. One shuffle with random.Random(20261227) over the sorted sets. Conversations with the same starting state (``initial_config`` as canonical JSON)
are linked and stay on one side; the sets are dealt out by conversation count (see ``assign``).

Sizes use the largest-remainder rule; ties go to the part named first in FRACTIONS (test).
"""

from __future__ import annotations

import json
import random
from collections import Counter

import pyarrow.parquet as pq

from eventjepa.traces import dump
from eventjepa.traces_ext import BFCL_VARIANTS, RAW_DIR, SPLIT_DIR, bfcl_cluster, bfcl_records

SEED = 20261227
SWE_FRACTIONS = {"test": 0.35, "train": 0.50, "val": 0.15}
BFCL_FRACTIONS = {"test": 0.5, "train": 0.4, "val": 0.1}
ORDER = ("train", "val", "test")


def sizes(n: int, fractions: dict[str, float]) -> dict[str, int]:
    exact = {k: n * f for k, f in fractions.items()}
    out = {k: int(v + 1e-9) for k, v in exact.items()}
    by_remainder = sorted(fractions, key=lambda k: -round(exact[k] - out[k], 9))
    for k in by_remainder[: n - sum(out.values())]:
        out[k] += 1
    return out


def assign(stratum: dict[str, str], fractions: dict[str, float], links: list[list[str]] = ()) -> dict[str, list[str]]:
    """Clusters per part. ``stratum`` maps every cluster to its stratum; ``links`` are the sets of
    clusters that must stay together.

    Sets are taken in shuffled order. Each goes to the first of train, val and test that still
    has room for all its members, counted per stratum. Without links this is a plain cut.
    """
    linked = {c for members in links for c in members}
    sets = sorted([sorted(v) for v in links] + [[c] for c in stratum if c not in linked])
    random.Random(SEED).shuffle(sets)
    room = {}
    for kind in set(stratum.values()):
        for part, n in sizes(sum(k == kind for k in stratum.values()), fractions).items():
            room[part, kind] = n
    parts: dict[str, list[str]] = {p: [] for p in ORDER}
    for members in sets:
        need = Counter(stratum[c] for c in members)
        part = next((p for p in ORDER if all(room[p, k] >= n for k, n in need.items())), None)
        if part is None:
            raise ValueError(f"no part has room for the linked set {members}")
        parts[part] += members
        for k, n in need.items():
            room[part, k] -= n
    return {p: sorted(v) for p, v in parts.items()}


def linked_conversations(records: list[dict]) -> list[list[str]]:
    """Base conversations with the same starting state (canonical JSON of ``initial_config``)."""
    sets: dict[str, list[str]] = {}
    for d in records:
        sets.setdefault(dump(d["initial_config"]), []).append(bfcl_cluster(d["id"]))
    return sorted(sorted(v) for v in sets.values())


def swe_split() -> dict:
    table = pq.read_table(RAW_DIR / "swe_openhands" / "trajectories.parquet", columns=["repo", "instance_id"],
                          use_threads=False)
    repos, tasks = table["repo"].to_pylist(), table["instance_id"].to_pylist()
    runs = Counter(repos)
    tasks_of = Counter(repo for repo, _ in set(zip(repos, tasks)))
    parts = assign(dict.fromkeys(runs, "all"), SWE_FRACTIONS)
    counts = {p: {"repositories": len(v), "tasks": sum(tasks_of[r] for r in v), "runs": sum(runs[r] for r in v)}
              for p, v in parts.items()}
    return {"dataset": "swe_openhands", "unit": "repository (task_group is swe_openhands/<repo>)", "seed": SEED,
            "fractions": SWE_FRACTIONS, "counts": counts, **parts}


def bfcl_split() -> dict:
    records = bfcl_records("base")
    classes = {bfcl_cluster(d["id"]): d["involved_classes"] for d in records}
    sets = linked_conversations(records)
    stratum = {c: "several" if len(set(v)) > 1 else "one" for c, v in classes.items()}
    parts = assign(stratum, BFCL_FRACTIONS, [v for v in sets if len(v) > 1])
    counts = {p: {"conversations": len(v)} | {k: sum(stratum[c] == k for c in v) for k in ("one", "several")}
              for p, v in parts.items()}
    return {"dataset": "bfcl_multi_turn", "unit": "base conversation: the number at the end of id, zero-padded to three digits; "
            "conversations with the same starting state stay together",
            "linked_sets": len(sets), "linked_sets_of_several": [v for v in sets if len(v) > 1],
            "applies_to_variants": list(BFCL_VARIANTS), "strata": "one or several involved classes", "seed": SEED,
            "fractions": BFCL_FRACTIONS, "counts": counts, **parts}


def main() -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in (("swe_openhands", swe_split), ("bfcl_multi_turn", bfcl_split)):
        out = build()
        (SPLIT_DIR / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(name, json.dumps(out["counts"]))


if __name__ == "__main__":
    main()
