"""Guard on the test split, folds and feature provenance of the H5 monitoring study."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from eventjepa import monitor as m

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "configs" / "splits" / "maadbench.json"
CACHE = ROOT / "data" / "processed" / "embeddings" / "maadbench"
SCHEMA = m.Schema(("observer", "item_manager", "clue_solver", "planner"),
                  ("route", "tool_call", "message", "finish"), link_note="clue_problem_ids")
RUNS = ROOT / "data" / "processed" / "traces" / "maadbench" / "runs.jsonl"


def write_dataset(folder, successes=(True, False, True)):
    """Three rooms, one run each, one room per side of the split."""
    rooms = [f"fake/gsm-hard/room_{i}" for i in range(3)]
    split = folder / "split.json"
    split.write_text(json.dumps({"train": rooms[:1], "val": rooms[1:2], "test": rooms[2:]}))
    runs, steps = [], []
    for i, (room, success) in enumerate(zip(rooms, successes, strict=True)):
        ids = {"run_id": f"{room}/m/t0", "task_id": f"{room}/m", "task_group": room}
        notes = json.dumps({"clue_problem_ids": [f"p{i}"], "source_file": f"x_{success}.json"})
        runs.append(ids | {"success": success, "failure_origin": None if success else "natural",
                           "worker_model": "m", "notes": notes})
        for t, agent in enumerate(["observer", "clue_solver"]):
            steps.append(ids | {"step_index": t, "agent": agent, "action_type": "message", "status": "ok",
                                "content": f"text {i} {t}", "step_label": None if success else "wrong"})
    for name, rows in (("runs", runs), ("steps", steps)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return split, rooms


def vectors_for(runs):
    texts = sorted({s["content"] for r in runs for s in r.steps})
    return {m.content_key(t): np.random.default_rng(len(t) + i).normal(size=8) for i, t in enumerate(texts)}


def test_default_load_returns_development_rooms_only(tmp_path):
    split, rooms = write_dataset(tmp_path)
    assert {r.room for r in m.load_runs(split, tmp_path, SCHEMA)} == set(rooms[:2])


def test_guard_refuses_test_rooms(tmp_path):
    split, rooms = write_dataset(tmp_path)
    final, log = tmp_path / "final", tmp_path / "log.md"
    final.mkdir()
    log.write_text("")
    outside = tmp_path / "other.yaml"
    outside.write_text("k: 2")
    paths = {"final_dir": final, "access_log": log}
    with pytest.raises(m.TestSplitError):
        m.load_runs(split, tmp_path, SCHEMA, rooms=rooms[2:], **paths)
    with pytest.raises(m.TestSplitError):
        m.load_runs(split, tmp_path, SCHEMA, rooms=rooms, **paths)
    for config in (None, outside, final / "missing.yaml", final / ".." / "other.yaml"):
        with pytest.raises(m.TestSplitError):
            m.load_runs(split, tmp_path, SCHEMA, confirmatory=True, final_config=config, **paths)
    with pytest.raises(ValueError):
        m.load_runs(split, tmp_path, SCHEMA, rooms=["unknown"], **paths)
    assert log.read_text() == ""


def test_confirmatory_path_logs_the_access(tmp_path):
    split, rooms = write_dataset(tmp_path)
    final, log = tmp_path / "final", tmp_path / "log.md"
    final.mkdir()
    (final / "jepa.yaml").write_text("k: 2")
    log.write_text("header\n")
    runs = m.load_runs(split, tmp_path, SCHEMA, confirmatory=True, final_config=final / "jepa.yaml",
                       final_dir=final, access_log=log)
    assert [r.room for r in runs] == rooms[2:]
    lines = log.read_text().splitlines()
    assert len(lines) == 2 and "jepa.yaml" in lines[1] and "1 test rooms" in lines[1]


@pytest.mark.skipif(not (CACHE / "meta.json").exists(), reason="embedding cache not built")
def test_no_test_room_in_the_embedding_cache():
    split, meta = json.loads(SPLIT.read_text()), json.loads((CACHE / "meta.json").read_text())
    assert set(meta["rooms"]) == set(split["train"]) | set(split["val"])
    assert not set(meta["rooms"]) & set(split["test"])
    # every cached vector belongs to a development step
    keys = {m.content_key(s["content"]) for r in m.load_runs(SPLIT, RUNS.parent, SCHEMA) for s in r.steps}
    assert set(np.load(CACHE / "vectors.npz")["keys"].tolist()) == keys


def test_labels_and_identifiers_never_reach_the_features(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    runs_a = m.load_runs(write_dataset(a, (True, False, True))[0], a, SCHEMA)
    runs_b = m.load_runs(write_dataset(b, (False, True, False))[0], b, SCHEMA)
    assert [r.success for r in runs_a] != [r.success for r in runs_b]
    for r in runs_a + runs_b:
        assert all(set(s) == set(SCHEMA.fields) for s in r.steps)
    vectors = vectors_for(runs_a)
    fa, fb = (m.build_features([r.steps for r in runs], vectors, SCHEMA) for runs in (runs_a, runs_b))
    for name in ("agent", "action", "text", "lengths"):
        assert torch.equal(getattr(fa, name), getattr(fb, name))


def test_feature_builder_ignores_every_other_field():
    steps = [{"agent": "observer", "action_type": "message", "content": "x"}]
    noisy = [steps[0] | {"success": False, "notes": "n", "failure_origin": "natural", "step_label": "wrong",
                         "run_id": "r", "task_id": "t", "status": "error"}]
    vectors = {m.content_key("x"): np.arange(4.0)}
    fa, fb = m.build_features([steps], vectors, SCHEMA), m.build_features([noisy], vectors, SCHEMA)
    assert all(torch.equal(getattr(fa, n), getattr(fb, n)) for n in ("agent", "action", "text", "lengths"))
    assert set(SCHEMA.fields) == {"agent", "action_type", "content"}


def fake_runs(problem_sets):
    return [m.Run(f"r{i}", f"t{i}", f"d/{'ab'[i % 2]}/{i}", True, "m", False, frozenset(p))
            for i, p in enumerate(problem_sets)]


def test_folds_keep_linked_rooms_together():
    runs = fake_runs([{1}, {2}, {1, 3}, {4}, {3}, {5}, {6}, {4, 7}, {8}, {9}])
    sets = m.linked_rooms(runs)
    assert sorted(map(len, sets)) == [1, 1, 1, 1, 1, 2, 3]
    folds = m.grouped_folds(sets, 3, seed=0)
    assert sorted(r for f in folds for r in f) == sorted(r.room for r in runs)
    owner = {room: i for i, f in enumerate(folds) for room in f}
    assert all(len({owner[r] for r in s}) == 1 for s in sets)


@pytest.mark.skipif(not RUNS.exists(), reason="traces not converted")
def test_real_folds_and_inner_splits_share_no_clue_problem():
    runs = m.load_runs(SPLIT, RUNS.parent, SCHEMA)
    split = json.loads(SPLIT.read_text())
    assert not {r.room for r in runs} & set(split["test"])
    problems = {}
    for r in runs:
        problems.setdefault(r.room, set()).update(r.problems)
    sets = m.linked_rooms(runs)
    folds = m.grouped_folds(sets, 5, 20261227)
    assert sorted(r for f in folds for r in f) == sorted(split["train"] + split["val"])

    def used(rooms):
        return set().union(*(problems[r] for r in rooms))

    for i, held in enumerate(folds):
        train = set(problems) - set(held)
        inner = m.inner_split(sets, train, 0.15, i)
        assert inner and not used(held) & used(train)
        assert not used(inner) & used(train - inner)


@pytest.mark.parametrize("name", ["notes", "success", "failure_origin", "step_label", "run_id", "task_id"])
def test_schema_refuses_labels_and_identifiers(name):
    with pytest.raises(ValueError):
        m.Schema(("a",), ("message",), text_field=name)
