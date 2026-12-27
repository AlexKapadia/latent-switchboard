"""Event-log study: objectives, controls, label budget, selection, H4 input and the test guard."""

import copy
import itertools
import random

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from threadpoolctl import threadpool_limits

from eventjepa import eventlog_experiment as ex
from eventjepa.baselines import aggregate_prefixes, last_activity_rate
from eventjepa.data import Vocabulary
from eventjepa.metrics import auc, prefix_auc
from eventjepa.objectives import random_directions, sigreg
from eventjepa.pretrain import (
    OBJECTIVES, Task, augment_once, build_objective, draw_mask, embed_cases, mine_patterns, new_encoder, pretrain, splice,
    stopping_value, two_views,
)
from eventjepa.probe import fit_probe, linear_probe, validation_fraction, validation_subset
from eventjepa.realdata import LogSpec, label_bpic2012, prepare

TINY = {"width": 16, "depth": 1, "heads": 2, "dropout": 0.0, "lr": 3e-3}
OWN = {
    "tau": 0.99, "horizons": [1, 2], "weights": [25, 25, 1], "sigreg_weight": 0.05, "mask_rate": 0.3,
    "augmentation": "low",
}
FAST = {
    "pretrain": {"max_epochs": 1, "patience": 1, "batch_size": 64},
    "supervised": {"max_epochs": 2, "patience": 2, "batch_size": 64, "min_steps": 2},
}
SPEC = LogSpec(files=(), label=label_bpic2012, tasks=("accepted", "declined", "cancelled"), published={},
               event_attributes=("lifecycle:transition",), lifecycle_in_activity=True)


def loans(n=600, seed=0):
    """Loan log in the vocabulary of BPI 2012. The number of calls depends weakly on the outcome;
    a tenth of the cases ends without a label."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        t = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=float(rng.uniform(0, 200)))
        end = rng.choice(["ACCEPTED", "DECLINED", "CANCELLED", "none"], p=[0.4, 0.15, 0.35, 0.1])

        def add(activity, seconds):
            nonlocal t
            t += pd.Timedelta(seconds=float(seconds))
            rows.append((f"c{i:04d}", activity, f"r{rng.integers(5)}", t, "COMPLETE"))

        add("A_SUBMITTED", 0)
        for _ in range(rng.integers(2, 8)):
            add(rng.choice(["W_call", "W_check"], p=[0.7, 0.3] if end == "ACCEPTED" else [0.4, 0.6]),
                rng.exponential(43200))
        add("O_CREATED", 5)
        add("O_SENT", 5)
        if end != "none":
            add(f"O_{end}", rng.exponential(86400))
            add("W_check", 60)
    return pd.DataFrame(rows, columns=["case_id", "activity", "resource", "timestamp", "lifecycle:transition"])


@pytest.fixture(scope="module")
def log():
    return prepare(loans(), "synthetic", SPEC)


@pytest.fixture(scope="module")
def whole(log):
    """The study with all five tasks."""
    return ex.make_study(log)


@pytest.fixture(scope="module")
def study(whole):
    return whole.only(whole.names("outcome"))


def objective_for(name, study, seed=0, **changes):
    encoder = ex.make_encoder(study, TINY, seed)
    return build_objective(name, encoder, study.scaler, {**OWN, **changes}, study.train, len(study.activities),
                           len(study.resources))


# ---------------------------------------------------------------- data


def test_development_cases_match_the_data_module(log, study):
    """Same cases, labels and usable prefixes as PreparedLog.prefixes, up to the length limit."""
    for part, cases in (("train", study.train), ("val", study.val)):
        for t, task in enumerate(study.tasks):
            want = log.prefixes(task.name)
            want = want[(want["split"] == part) & (want["k"] <= study.max_len)]
            i, k, y = ex.task_rows(cases, t)
            got = set(zip(cases.ids[i], k + 1, y))
            assert got == set(zip(want["case_id"], want["k"], want["y"]))


def test_no_test_case_and_no_label_event_in_a_study(log, study):
    test_ids = set(log.split.ids("test"))
    names = {i: a for a, i in study.activities.ids.items()}
    revealing = {f"O_{x}-COMPLETE" for x in ("ACCEPTED", "DECLINED", "CANCELLED")}
    for cases in (study.train, study.val):
        assert not test_ids & set(cases.ids)
        labelled = cases.usable.any(axis=(1, 2))
        assert labelled.any() and not labelled.all()
        seen = {names.get(a) for a in np.unique(cases.activity[labelled])}
        assert not seen & revealing
        for c, n in zip(cases.activity, cases.length):
            assert (c[:n] > 0).all() and (c[n:] == 0).all()


def test_times_match_the_shared_featurizer(log, study):
    from eventjepa.data import log_times

    case = study.train.ids[0]
    n = study.train.length[0]
    stamps = log.events[log.events["case_id"] == case]["timestamp"].iloc[:n]
    want = (log_times(stamps) - study.scaler.mean) / study.scaler.std
    np.testing.assert_allclose(study.scaler(study.train.elapsed[:1, :n])[0], want, rtol=1e-4, atol=1e-5)


def test_prefix_limit():
    assert ex.prefix_limit(pd.Series(range(1, 101))) == 40
    assert ex.prefix_limit(pd.Series(range(1, 11))) == 9


# ---------------------------------------------------------------- objectives and controls


@pytest.mark.parametrize("name", OBJECTIVES)
def test_objective_learns_and_does_not_collapse(name, study):
    objective = objective_for(name, study)
    result = pretrain(objective, study.train, study.val, seed=0, lr=3e-3, max_epochs=8, patience=8, batch_size=64)
    first, last = result.history[0], result.history[-1]
    assert last["train_loss"] < first["train_loss"]
    assert min(r["val_loss"] for r in result.history[1:]) < first["val_loss"]
    assert not result.void
    for key in ("embedding_std_min", "embedding_std_mean", "embedding_std_within_position", "participation_ratio"):
        assert np.isfinite(last[key])


def test_collapsed_run_is_void(study):
    objective = objective_for("jepa", study, weights=[1, 0, 0])
    with torch.no_grad():
        for p in objective.encoder.parameters():
            p.zero_()
    assert pretrain(objective, study.train, study.val, seed=0, lr=0.0, max_epochs=1).void


def test_pretraining_never_reads_labels(study):
    def weights(train, val):
        o = objective_for("jepa", study)
        return pretrain(o, train, val, seed=0, lr=1e-3, max_epochs=2).encoder.state_dict()

    blind = []
    for cases in (study.train, study.val):
        c = copy.deepcopy(cases)
        c.target[:] = np.nan
        c.strata[:] = "hidden"
        c.usable[:] = False
        blind.append(c)
    a, b = weights(study.train, study.val), weights(*blind)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_mask_covers_real_events_only_and_every_case():
    lengths = torch.tensor([1, 3, 10])
    masked = draw_mask(lengths, 10, 0.3, torch.Generator().manual_seed(0))
    inside = torch.arange(10) < lengths[:, None]
    assert not (masked & ~inside).any() and masked.any(dim=1).all()
    many = draw_mask(torch.full((2000,), 20), 20, 0.3, torch.Generator().manual_seed(0))
    assert many.float().mean().item() == pytest.approx(0.3, abs=0.01)


def test_masked_event_never_reaches_the_network(study):
    """Changing the content of masked events changes no embedding, so the loss can use it only as
    the target; changing an unmasked event does change embeddings."""
    encoder = ex.make_encoder(study, TINY, 0).eval()
    batch = objective_for("masked", study).batch(study.train, np.arange(20))
    masked = draw_mask(batch["lengths"], batch["activity"].shape[1], 0.3, torch.Generator().manual_seed(1))
    z = encoder({**batch, "masked": masked})
    for where, same in ((masked, True), (~masked, False)):
        changed = dict(batch)
        changed["activity"] = torch.where(where, 3, batch["activity"])
        changed["resource"] = torch.where(where, 2, batch["resource"])
        changed["times"] = torch.where(where[..., None], 7.0, batch["times"])
        assert torch.equal(encoder({**changed, "masked": masked}), z) is same


def test_shuffled_control_permutes_the_targets(study, monkeypatch):
    from eventjepa import train as train_module

    seen = []
    original = train_module.prediction_loss
    monkeypatch.setattr(train_module, "prediction_loss", lambda p, t: seen.append(t.clone()) or original(p, t))
    for name in ("jepa", "jepa_shuffled_target"):
        objective_for(name, study).eval().loss(study.train, np.arange(50), torch.Generator().manual_seed(0))
    plain, shuffled = seen
    assert plain.shape == shuffled.shape and not torch.allclose(plain, shuffled)
    assert (plain != shuffled).any(dim=1).float().mean() > 0.9
    order = [torch.from_numpy(np.lexsort(x.detach().numpy().T)) for x in (plain, shuffled)]
    assert torch.equal(plain[order[0]], shuffled[order[1]])  # the same rows, in another order


def test_random_predictor_control_keeps_its_predictor(study):
    for name, fixed in (("jepa_random_predictor", True), ("jepa", False)):
        o = objective_for(name, study)
        before = copy.deepcopy(o.predictor.state_dict())
        encoder_before = copy.deepcopy(o.encoder.state_dict())
        pretrain(o, study.train, study.val, seed=0, lr=1e-3, max_epochs=1)
        after = o.predictor.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before) is fixed
        assert any(not torch.equal(encoder_before[k], v) for k, v in o.encoder.state_dict().items())


def test_regulariser_only_ignores_the_prediction_term(study):
    o = objective_for("regulariser_only", study).eval()
    total, terms = o.loss(study.train, np.arange(50), torch.Generator())
    assert total.item() == pytest.approx(25 * terms["variance"].item() + terms["covariance"].item(), rel=1e-5)
    assert terms["prediction"] > 0


def test_sigreg_value_and_order():
    """All-zero embeddings give about 0.409 n (derived in t4_jepa.md); normal ones are far lower."""
    directions = random_directions(8, 64, torch.Generator().manual_seed(0))
    torch.testing.assert_close(directions.norm(dim=0), torch.ones(64))
    assert sigreg(torch.zeros(100, 8), directions).item() == pytest.approx(40.9, abs=0.5)
    torch.manual_seed(0)
    assert sigreg(torch.randn(100, 8), directions).item() < 3


def test_augmentations():
    sequences = [[2, 3, 4], [2, 5, 4], [2, 4]] * 5
    patterns = mine_patterns(sequences)
    assert set(patterns.insertions[2, 4]) == {(3,), (5,)}
    assert (2, (3,), 4) in patterns.deletions
    assert set(patterns.replacements[2, 4]) == {(3,), (5,)}
    events = [(2, 7, 0.0), (3, 8, 5.0), (4, 9, 9.0)]
    rng = random.Random(0)
    results = {tuple(e[0] for e in augment_once(events, patterns, rng)) for _ in range(50)}
    assert results == {(2, 4), (2, 5, 4)}
    assert splice(events, 1, 2, (5, 6)) == [(2, 7, 0.0), (5, 8, 5.0), (6, 8, 5.0), (4, 9, 9.0)]
    for _ in range(100):
        first, second = two_views([(6, 1, 0.0), (6, 1, 2.0)], patterns, rng, 2)  # only random edits apply
        for v in (first, second):
            assert v and all(a[2] <= b[2] for a, b in zip(v, v[1:]))


# ---------------------------------------------------------------- labels, probe, selection


def test_runs_see_exactly_the_allowed_labels(study, tmp_path, monkeypatch):
    """Every arm is fitted on the training subset and selects on the validation subset only."""
    seen = []

    def probe_spy(x, y, x_val, y_val, score, **kw):
        seen.append((len(y), len(y_val)))
        return fit_probe(x, y, x_val, y_val, score, **kw)

    def supervised_spy(encoder, train, val, *args, **kwargs):
        seen.append((set(train.ids), set(val.ids)))
        return original(encoder, train, val, *args, **kwargs)

    original = ex.train_supervised
    monkeypatch.setattr(ex, "fit_probe", probe_spy)
    monkeypatch.setattr(ex, "train_supervised", supervised_spy)
    for fraction in (0.1, 0.5):
        rows = ex.labelled_rows(study.train, fraction, 3)
        allowed = ex.labelled_rows(study.val, validation_fraction(fraction), 3)
        n = int(study.train.usable.any(axis=(1, 2)).sum())
        assert len(rows) == int(fraction * n)
        args = (tmp_path, study, study, "ids")
        seen.clear()
        ex.evaluate_method(*args, "supervised_scratch", TINY, 3, fraction, FAST, study.val)
        assert seen == [(set(study.train.ids[rows]), set(study.val.ids[allowed]))]
        seen.clear()
        ex.evaluate_method(*args, "random_encoder_probe", TINY, 3, fraction, FAST, study.val)
        want = [(study.train.usable[rows][..., t].sum(), study.val.usable[allowed][..., t].sum()) for t in range(3)]
        assert seen == want


def test_hidden_labels_do_not_change_any_arm(study, tmp_path):
    """Corrupting the labels outside the allowed subsets leaves every prediction unchanged."""
    fraction, seed = 0.2, 1
    kept = [ex.labelled_rows(study.train, fraction, seed), ex.labelled_rows(study.val, fraction, seed)]
    corrupted = copy.deepcopy(study)
    for cases, rows in zip((corrupted.train, corrupted.val), kept):
        hidden = np.setdiff1d(np.flatnonzero(cases.usable.any(axis=(1, 2))), rows)
        cases.target[hidden] = 1 - cases.target[hidden]
    pick = {len(study.train): kept[0], len(study.val): kept[1]}
    original = ex.labelled_rows
    ex.labelled_rows = lambda cases, f, s: pick[len(cases)]  # the draw itself is stratified by label
    try:
        for i, method in enumerate(("last_activity", "logreg_agg", "gbt_agg", "supervised_scratch", "jepa_probe")):
            cfg = {**TINY, **OWN}
            a, b = (
                ex.evaluate_method(tmp_path / f"{i}{j}", s, s, "ids", method, cfg, seed, fraction, FAST, study.val)
                for j, s in enumerate((study, corrupted))
            )
            assert a["scores"]["score"] == b["scores"]["score"], method
            assert a["selection"]["score"] == b["selection"]["score"], method
    finally:
        ex.labelled_rows = original


def test_label_subsets_are_nested_and_cover_all_classes(study):
    small, large = ex.labelled_rows(study.train, 0.05, 0), ex.labelled_rows(study.train, 0.5, 0)
    assert set(small) < set(large)
    assert study.train.target[small, 0].sum(axis=0).min() >= 1


def test_validation_rule():
    assert [validation_fraction(f) for f in (0.01, 0.1, 1.0)] == [0.1, 0.1, 1.0]
    y = np.array([0] * 500 + [1] * 500)
    assert len(validation_subset(y, 0.01, 0)) == 100
    rng = np.random.default_rng(0)
    x, labels = rng.normal(size=(400, 4)), rng.integers(0, 2, 400)
    allowed = validation_subset(labels, 0.01, 0)
    spoiled = labels.copy()
    hidden = np.setdiff1d(np.arange(400), allowed)
    train = (x, labels)
    seen = []

    class Spy(np.ndarray):
        def __getitem__(self, i):
            seen.append(i)
            return super().__getitem__(i)

    linear_probe(train, (x.view(Spy), spoiled), (x, labels), 0.01, 0)
    assert not set(np.concatenate([np.atleast_1d(i) for i in seen if isinstance(i, np.ndarray)])) & set(hidden)


def test_one_class_gives_the_base_rate_and_is_counted(study, tmp_path):
    s = copy.deepcopy(study)
    s.train.target[..., 1] = 0
    out = ex.evaluate_method(tmp_path, s, s, "ids", "logreg_agg", None, 0, 0.5, {}, s.val)
    assert out["one_class_tasks"] == 1
    assert out["scores"]["per_task"]["declined"]["weighted_prefix_auc"] == pytest.approx(0.5)


def test_shuffled_training_labels_give_chance(study, tmp_path):
    """Mean over permutations of the training labels, probing a pretrained encoder."""
    objective = objective_for("jepa", study)
    pretrain(objective, study.train, study.val, seed=0, lr=1e-3, max_epochs=2)
    z = [embed_cases(objective.encoder, c, study.scaler) for c in (study.train, study.val)]
    labelled = np.flatnonzero(study.train.usable.any(axis=(1, 2)))
    rng, values = np.random.default_rng(0), []
    for _ in range(20):
        train = copy.deepcopy(study.train)
        # outcomes are constant within a case, so whole cases exchange their labels
        train.target[labelled] = train.target[rng.permutation(labelled), :1]
        _, p, _, _ = ex.fit_per_task(fit_probe, z[0], z[1], z[1], train, study.val, study.val, study.tasks)
        values.append(ex.score_cases(study.val, p, study.tasks)["score"])
    assert abs(np.mean(values) - 0.5) < 0.05


def test_prefix_auc_weights_and_undefined_lengths():
    y = np.array([0, 1, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.9, 0.9, 0.1, 0.5, 0.2, 0.3])
    k = np.array([1, 1, 2, 2, 2, 3, 3])
    mean, table = prefix_auc(y, p, k)
    second = auc(y[2:5], p[2:5])
    assert mean == pytest.approx((2 * 1.0 + 3 * second) / 5)
    assert np.isnan(table[3][0]) and table[3][1] == 2


def test_classical_features_use_the_prefix_only(study):
    c = study.train.take(np.arange(10))
    x = aggregate_prefixes(c.activity, c.resource, study.scaler(c.elapsed), len(study.activities), len(study.resources))
    later = copy.deepcopy(c)
    later.activity[:, 3:] = 2
    later.resource[:, 3:] = 2
    later.elapsed[:, 3:] += 1e6
    x2 = aggregate_prefixes(later.activity, later.resource, study.scaler(later.elapsed), len(study.activities),
                            len(study.resources))
    np.testing.assert_array_equal(x[:, :3], x2[:, :3])
    assert x[0, 2, : len(study.activities)].sum() == 3
    rate = last_activity_rate(np.array([2, 2, 3]), np.array([1, 0, 1]), np.array([2, 3, 4]), 5)
    np.testing.assert_allclose(rate, [0.5, 1.0, 2 / 3])


# ---------------------------------------------------------------- search and H4 input


def test_config_sampler():
    for method in ex.OWN_SPACE:
        a = ex.sample_configs(method)
        assert a == ex.sample_configs(method) and len(a) == 12
        assert a != ex.sample_configs(method, seed=1)
        encoders = [tuple(c[k] for k in ex.ENCODER_SPACE) for c in a]
        assert len(set(encoders)) == 12
        assert encoders == [tuple(c[k] for k in ex.ENCODER_SPACE) for c in ex.sample_configs("jepa_probe")]
        for c in a:
            for key, options in {**ex.ENCODER_SPACE, **ex.OWN_SPACE[method]}.items():
                assert c[key] in [list(o) if isinstance(o, tuple) else o for o in options]
    assert ex.sample_configs("jepa_probe") == ex.sample_configs("jepa_shuffled_target")


def test_text_input_depends_on_the_name_only():
    """The same activity name gets the same encoding whatever log's vocabulary holds it."""
    rng = np.random.default_rng(0)
    vector_of = {a: rng.normal(size=12).astype(np.float32) for a in ("x", "y", "z", "w")}
    encodings = []
    for names in (["x", "y", "z"], ["w", "y", "z"]):
        vocabulary = Vocabulary(names)
        encoder = new_encoder(TINY, 0, len(vocabulary), 5, 10, ex.text_table(vocabulary, vector_of)).eval()
        assert encoder.resource is None
        ids = torch.from_numpy(vocabulary.encode(["y", "z", "y"]))[None]
        batch = {"activity": ids, "times": torch.zeros(1, 3, 2), "resource": torch.randint(0, 5, (1, 3))}
        encodings.append(encoder(batch))
    torch.testing.assert_close(*encodings, rtol=0, atol=0)


# ---------------------------------------------------------------- jobs and the test guard


def write_study(root, whole):
    folder = root / "runs/dev_eventlog/cache"
    folder.mkdir(parents=True)
    import pickle

    (folder / "synthetic_ids.pkl").write_bytes(pickle.dumps(whole))
    ex.get_study.cache_clear()


def test_development_job_rows(whole, tmp_path):
    write_study(tmp_path, whole)
    job = {"log": "synthetic", "source": "synthetic", "input": "ids", "method": "jepa_probe", "tasks": "outcome", "stage": "final",
           "config_id": 0, "cfg": {**TINY, **OWN}, "seed": 0, "fractions": [0.1, 1.0], "training": FAST}
    threads = torch.get_num_threads()
    rows, details = ex.run_job(tmp_path, job, "nogit")
    again, _ = ex.run_job(tmp_path, job, "nogit")  # reloads the encoder
    torch.set_num_threads(threads)
    assert [r["value"] for r in rows] == [r["value"] for r in again]
    assert all(r["split"] == "val" and set(ex.ROW_FIELDS) <= set(r) and r["collapsed"] is False for r in rows)
    scored = [r for r in rows if r["hypothesis"]]
    assert {r["hypothesis"] for r in scored} == {"H3"} and {r["metric"] for r in scored} == {"weighted_prefix_auc"}
    assert {r["setting"] for r in scored} == {
        f"labels={f},task={t}" for f in ("0.1", "1") for t in ("accepted", "declined", "cancelled")}
    assert {r["metric"] for r in rows if r["hypothesis"] is None} == {
        "score", "selection_score", "one_class_tasks", "undefined_tasks"}
    assert len(details) == 2 and len(details[0]["per_prefix"]["accepted"]) > 1
    assert not (tmp_path / "results").exists()


def frozen(root, seeds=(0,)):
    path = root / "configs/final/arm.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({
        "log": "synthetic", "source": "synthetic", "input": "ids", "method": "logreg_agg", "config": None,
        "config_per_fraction": False, "training": {}, "seeds": list(seeds), "label_fractions": [1.0],
    }))
    return path


def test_guard_refuses_without_flag_or_frozen_configuration(log, study, tmp_path):
    path = frozen(tmp_path)
    (tmp_path / "results").mkdir()
    access = tmp_path / "results/TEST_ACCESS.md"
    access.write_text("log\n")
    outside = tmp_path / "configs/other.yaml"
    outside.write_text(path.read_text())
    escape = tmp_path / "configs/final/../other.yaml"
    for flag, config in itertools.product((False, None, 1), (path,)):
        with pytest.raises(PermissionError):
            ex.load_test_cases(log, study, flag, config, tmp_path, "x")
        with pytest.raises(PermissionError):
            ex.run_confirmatory(tmp_path, config, flag, load=lambda entry, name: pytest.fail("log was opened"))
    for config in (outside, escape, tmp_path / "configs/final/missing.yaml"):
        with pytest.raises(PermissionError):
            ex.load_test_cases(log, study, True, config, tmp_path, "x")
    assert access.read_text() == "log\n"
    access.unlink()
    with pytest.raises(PermissionError):
        ex.load_test_cases(log, study, True, path, tmp_path, "x")


def test_confirmatory_path_on_synthetic_data(log, whole, study, tmp_path):
    """The path works, logs the access, and scores exactly the prefixes of the data module."""
    write_study(tmp_path, whole)
    path = frozen(tmp_path, seeds=(0, 1))
    (tmp_path / "results").mkdir()
    access = tmp_path / "results/TEST_ACCESS.md"
    access.write_text("log\n")
    threads = torch.get_num_threads()
    rows = ex.run_confirmatory(tmp_path, path, True, load=lambda entry, name: log)
    torch.set_num_threads(threads)
    assert {r["split"] for r in rows} == {"test"} and (tmp_path / "results/results_eventlog.jsonl").exists()
    lines = access.read_text().splitlines()
    assert len(lines) == 2 and "configs/final/arm.yaml" in lines[1]
    cases = ex.load_test_cases(log, study, True, path, tmp_path, "x")
    saved = pd.read_parquet(tmp_path / "results/predictions_synthetic_from_synthetic_ids_outcome_logreg_agg.parquet")
    assert set(saved["seed"]) == {0, 1} and len(saved) == 2 * cases.usable.sum()
    for (seed, task), g in saved.groupby(["seed", "task"]):  # the rows follow from the stored predictions
        value, _ = prefix_auc(g["label"], g["score"], g["prefix_length"])
        row, = [r for r in rows if r["seed"] == seed and r["setting"] == f"labels=1,task={task}"]
        assert row["value"] == pytest.approx(value) and row["metric"] == "weighted_prefix_auc"
    for t, task in enumerate(study.tasks):
        want = log.prefixes(task.name)
        want = want[(want["split"] == "test") & (want["k"] <= study.max_len)]
        i, k, y = ex.task_rows(cases, t)
        assert set(zip(cases.ids[i], k + 1, y)) == set(zip(want["case_id"], want["k"], want["y"]))


# ---------------------------------------------------------------- next activity and remaining time


def test_process_targets_match_a_direct_loop(log, whole):
    names = {i: a for a, i in whole.next_activities.ids.items()}
    a, d = (next(i for i, t in enumerate(whole.tasks) if t.name == n) for n in ("next_activity", "remaining_time"))
    assert whole.tasks[a] == Task("next_activity", "multiclass", len(whole.next_activities))
    ends = 0
    for row in range(0, len(whole.train), 7):
        trace = log.events[log.events["case_id"] == whole.train.ids[row]]
        n = whole.train.pretrain_length[row]
        assert whole.train.usable[row, :, a].sum() == n == whole.train.usable[row, :, d].sum()
        for k in range(n):
            following = trace["activity"].iloc[k + 1] if k + 1 < len(trace) else ex.END
            ends += following == ex.END
            assert names[int(whole.train.target[row, k, a])] == following
            days = (trace["timestamp"].iloc[-1] - trace["timestamp"].iloc[k]).total_seconds() / 86400
            assert whole.train.target[row, k, d] == pytest.approx(days, abs=1e-3)
    assert ends > 0  # cases without an outcome are seen to their end


@pytest.mark.parametrize("group, metrics", [("next_activity", {"accuracy", "macro_f1"}), ("remaining_time", {"mae_days"})])
def test_every_arm_handles_the_extra_tasks(whole, tmp_path, group, metrics):
    s = whole.only(whole.names(group))
    scores = {}
    for method in ("majority", "last_activity", "logreg_agg", "gbt_agg", "random_encoder_probe", "supervised_scratch"):
        training = {"supervised": {**FAST["supervised"], "max_epochs": 15, "patience": 15}}
        with threadpool_limits(2):  # boosting on a small table is far slower on all cores
            out = ex.evaluate_method(tmp_path, s, whole, "ids", method, {**TINY, **OWN}, 0, 0.5, training, s.val)
        assert set(out["scores"]["per_task"][group]) == metrics
        assert all(np.isfinite(v) for v in out["scores"]["per_task"][group].values())
        assert out["n_train_cases"] == len(s.train) // 2  # every case has these labels
        scores[method] = out["scores"]["score"]
    if group == "next_activity":  # the log has a learnable order of events
        assert min(scores["last_activity"], scores["logreg_agg"], scores["supervised_scratch"]) > scores["majority"]
    else:
        assert scores["majority"] > -100 and scores["gbt_agg"] > scores["majority"] - 0.5


def test_task_scores_by_kind():
    k = np.array([1, 1, 2])
    metrics, table, score = ex.task_scores(Task("n", "multiclass", 4), np.array([2, 3, 3]), np.array([2, 2, 3]), k)
    assert metrics["accuracy"] == score == pytest.approx(2 / 3) and table == {1: (0.5, 2), 2: (1.0, 1)}
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    metrics, table, score = ex.task_scores(Task("r", "regression"), np.array([1.0, 2, 3]), np.array([2.0, 2, 1]), k)
    assert metrics == {"mae_days": pytest.approx(1.0)} and score == pytest.approx(-1.0) and table[2] == (2.0, 1)
    with pytest.raises(ValueError):
        Task("x", "ordinal")


def test_groups_of_tasks(whole):
    assert [t.name for t in whole.only(whole.names("outcome")).tasks] == ["accepted", "declined", "cancelled"]
    for names in (["accepted", "next_activity"], ["nothing"]):
        with pytest.raises(ValueError):
            whole.only(names)


def test_log_without_outcomes_uses_whole_traces(log):
    from types import SimpleNamespace

    bare = SimpleNamespace(name="bare", y=log.y[[]], cut=log.cut[[]], split=log.split, case_events=log.case_events)
    s = ex.make_study(bare)
    assert [t.name for t in s.tasks] == ["next_activity", "remaining_time"]
    size = log.case_events("train").groupby("case_id").size()
    np.testing.assert_array_equal(s.train.pretrain_length, np.minimum(size[s.train.ids], s.max_len))


def test_skipping_padding_changes_no_real_position(study):
    encoder = ex.make_encoder(study, TINY, 0).eval()
    c = study.train
    order = np.argsort(c.length)
    rows = np.r_[order[:80], order[-20:]]
    batch = objective_for("jepa", study).batch(c, rows)
    grouped, plain = encoder(batch), encoder._encode(batch)
    inside = torch.arange(plain.shape[1]) < batch["lengths"][:, None]
    torch.testing.assert_close(grouped[inside], plain[inside], atol=1e-5, rtol=1e-4)
    assert (grouped[~inside] == 0).any()  # trimming took place


def test_h4_rows_name_only_the_transfer_comparison():
    base = {"stage": "final", "tasks": "outcome", "log": "b", "input": "text"}
    assert ex.hypothesis_of({**base, "source": "a", "method": "jepa_probe"}) == "H4"
    assert ex.hypothesis_of({**base, "source": "b", "method": "supervised_scratch"}) == "H4"
    assert ex.hypothesis_of({**base, "source": "b", "method": "jepa_probe"}) is None
    assert ex.hypothesis_of({**base, "source": "a", "method": "jepa_probe", "stage": "search"}) is None
    assert ex.hypothesis_of({**base, "source": "b", "method": "jepa_probe", "input": "ids"}) == "H3"


def test_stopping_rules(study):
    record = {"epoch": 3, "val_loss": 5.0, "val_prediction": 2.0, "val_target_variance": 4.0}
    assert [stopping_value(record, r) for r in ("loss", "normalised", "fixed")] == [5.0, 0.5, -3]
    with pytest.raises(ValueError):
        stopping_value({"epoch": 0, "val_loss": 1.0}, "normalised")

    def run(name, **kw):
        return pretrain(objective_for(name, study), study.train, study.val, seed=0, lr=3e-3, max_epochs=6, patience=2, **kw)

    for name in ("jepa", "byol"):
        plain, fixed, normalised = run(name), run(name, stop="fixed"), run(name, stop="normalised")
        assert fixed.best_epoch == 5 and len(fixed.history) == 6
        ratio = [r["val_prediction"] / r["val_target_variance"] for r in normalised.history]
        assert normalised.best_epoch == int(np.argmin(ratio))
        assert plain.best_epoch == int(np.argmin([r["val_loss"] for r in plain.history]))
        n = min(len(plain.history), len(normalised.history))  # the rule changes the stop, not the training
        assert plain.history[:n] == normalised.history[:n]
    with pytest.raises(ValueError):
        run("masked", stop="normalised")


def test_target_variance_is_the_error_of_the_best_constant(study):
    o = objective_for("jepa", study).eval()
    _, terms = o.loss(study.train, np.arange(30), torch.Generator())
    batch = o.batch(study.train, np.arange(30))
    z = o.target(batch)
    goals = torch.cat([z[i, h:n] for h in o.horizons for i, n in enumerate(batch["lengths"].tolist())])
    assert terms["target_variance"].item() == pytest.approx(((goals - goals.mean(0)) ** 2).mean().item(), rel=1e-4)
