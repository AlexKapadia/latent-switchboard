import copy
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from eventjepa.data import Featurizer, make_synthetic_log, outcomes, prefix_log, temporal_split
from eventjepa.model import Encoder
from eventjepa.pipeline import METHODS, ROW_FIELDS, SHUFFLED, config_hash, git_commit, run, shuffled_probe
from eventjepa.train import embed, seed_everything

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    """The smoke configuration, made small."""
    c = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    c["seeds"] = [0]
    c["dataset"]["n_cases"] = 200
    c["model"].update(width=16, depth=1, heads=2)
    c["pretrain"]["epochs"] = 2
    c["supervised"]["epochs"] = 2
    c["eval"].update(label_fractions=[0.5], n_shuffles=2)
    return c


@pytest.fixture(scope="module")
def finished(cfg, tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    return root, run(cfg, root)


def test_rows_have_required_fields(cfg, finished):
    root, rows = finished
    on_disk = [json.loads(x) for x in (root / cfg["results_path"]).read_text().splitlines()]
    assert on_disk == rows
    assert {r["method"] for r in rows} == {*METHODS, SHUFFLED}
    for r in rows:
        assert tuple(r) == ROW_FIELDS
        assert r["config_hash"] == config_hash(cfg) and len(r["config_hash"]) == 64
        assert r["git_commit"] == "nogit"  # the temporary folder is not a repository
        assert r["metric"] in ("auc", "accuracy") and 0 <= r["value"] <= 1
        assert r["wall_seconds"] >= 0 and r["device"] == "cpu"
        assert r["collapsed"] is (False if r["method"].startswith("jepa") else None)
    epochs = [json.loads(x) for x in (root / "runs/smoke/train_log.jsonl").read_text().splitlines()]
    assert [e["epoch"] for e in epochs] == [0, 1]


def test_same_seed_gives_identical_values(cfg, finished, tmp_path):
    again = run(cfg, tmp_path)
    assert [r["value"] for r in again] == [r["value"] for r in finished[1]]


def test_collapsed_run_is_marked(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["pretrain"]["collapse_threshold"] = 1e6
    rows = run(c, tmp_path)
    assert all(r["collapsed"] is True for r in rows if r["method"].startswith("jepa"))


def test_synthetic_rows_never_go_to_results(cfg, tmp_path):
    c = {**cfg, "results_path": "results/x.jsonl"}
    with pytest.raises(ValueError):
        run(c, tmp_path)


def test_config_hash_ignores_key_order(cfg):
    assert config_hash(dict(reversed(cfg.items()))) == config_hash(cfg)
    assert config_hash({**cfg, "seeds": [1]}) != config_hash(cfg)


def test_git_commit_without_repository(tmp_path):
    assert git_commit(tmp_path) == "nogit"


def test_shuffled_labels_give_chance_auc():
    split = temporal_split(make_synthetic_log(1000, seed=0))
    f = Featurizer(split.train)
    parts = [f.encode(prefix_log(s, 8)) for s in (split.train, split.val, split.test)]
    seed_everything(0)
    encoder = Encoder(len(f.activities), len(f.resources), width=32, depth=1, heads=2)
    z = [embed(encoder, p).numpy() for p in parts]
    y = [outcomes(p) for p in parts]
    assert abs(shuffled_probe(z, y, 1.0, seed=0, n_repeats=20)["auc"] - 0.5) < 0.05


def test_smoke_check_catches_failures(cfg):
    spec = importlib.util.spec_from_file_location("check_smoke", ROOT / "scripts" / "check_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    auc = {"jepa_probe": 0.7}
    rows = [
        {**dict.fromkeys(ROW_FIELDS), "config_hash": config_hash(cfg), "seed": 0, "method": m,
         "setting": "prefix=8,labels=0.5", "metric": "auc", "value": auc.get(m, 0.5),
         "collapsed": False if m.startswith("jepa") else None}
        for m in (*METHODS, SHUFFLED)
    ]
    assert module.check(cfg, rows) == []
    index = {r["method"]: i for i, r in enumerate(rows)}
    for method, change in [
        ("jepa_probe", {"value": 0.6}), ("jepa_probe", {"collapsed": True}), ("jepa_probe", {"value": None}),
        (SHUFFLED, {"value": 0.65}), ("majority", {"config_hash": "x"}),
    ]:
        bad = copy.deepcopy(rows)
        bad[index[method]].update(change)
        assert module.check(cfg, bad), (method, change)
    assert module.check(cfg, rows[1:])
