"""scripts/aggregate.py on synthetic folders. All numbers here are invented to steer the rules."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aggregate as A  # noqa: E402

FROZEN = {
    "ceiling_tasks": 20, "h1_time_margin": 0.1, "h1_tasks": 40, "h1_repeats": 2, "h2_tasks": 40,
    "h2_seeds": [0, 1], "h5_k": 4, "h5_runs": 80, "h5_seeds": [0, 1],
}
H5_SECONDARY = ("testbed", "misrouted", "natural", "injected")


def run(router, task, repeat, success=True, wall=10.0, routing=0.0, group=None):
    return {"run_id": f"{router}.{task}.{repeat}", "task_id": f"t{task}", "task_group": group or f"g{task % 10}",
            "router": router, "success": success, "wall_seconds": wall, "routing_seconds": routing,
            "tokens_total": 1000, "routing_tokens": 100}


def ceiling_runs(share=0.2):
    return [run("llm_supervisor", t, r, routing=10 * share) for t in range(20) for r in range(2)]


def h1_runs(lost=0, ours_seconds=5.0, noisy=False):
    """The reference always succeeds. Ours fails on `lost` tasks, or half of ours and half of the reference's fail."""
    out = []
    for t in range(40):
        for r in range(2):
            ours, ref = t >= lost, True
            if noisy:
                ours, ref = (t % 10) % 2 == 0, (t % 10) % 2 == 1
            out += [run("jepa", t, r, ours, ours_seconds), run("llm_supervisor", t, r, ref, 10.0)]
    return out


def row(hypothesis, dataset, method, setting, metric, value, seed=0, **extra):
    return {"config_hash": "c", "git_commit": "abc", "seed": seed, "dataset": dataset, "method": method, "setting": setting,
            "metric": metric, "value": value, "collapsed": False, "split": "test", "hypothesis": hypothesis, **extra}


def h2_rows(gain_all=0.2, gain_few=0.2, controls=0.2):
    out = []
    for train, gain in (("all", gain_all), ("8", gain_few)):
        others = {m: gain for m in A.H2_COMPARATORS} | {m: controls for m in A.H2_CONTROLS}
        for method in ("jepa", *others):
            for t in range(40):
                for seed in (0, 1):
                    value = 0.7 + 0.01 * (t % 7) - (0 if method == "jepa" else others[method] + 0.01 * (-1) ** t)
                    out.append(row("H2", "workbench", method, f"train={train}", A.H2_METRIC, value, seed,
                                   unit=f"t{t}", cluster=f"g{t % 10}", weight=1 + t % 3))
    return out


def auc_rows(hypothesis, gains, noise=0.002):
    """gains: (log, fraction) -> mean difference."""
    out = []
    for (log, fraction), gain in gains.items():
        for seed in range(5):
            for task in ("a", "b", "c"):
                for method in ("jepa_probe", "supervised_scratch"):
                    value = 0.7 + (gain + noise * (seed - 2) if method == "jepa_probe" else 0)
                    out.append(row(hypothesis, log, method, f"labels={fraction},task={task}", A.AUC_METRIC, value, seed))
    return out


def h3_rows(g2012=0.05, g2017=0.05, noise=0.002):
    return auc_rows("H3", {(log, f): g for log, g in (("bpic2012", g2012), ("bpic2017", g2017)) for f in (0.01, 0.1)}, noise)


def h4_rows(low=0.01, high=0.01):
    return auc_rows("H4", {("bpic2017", 0.01): low, ("bpic2017", 0.1): high})


def h5_rows(right=0.9, scramble=1.0, agree=H5_SECONDARY, k=4):
    """20 tasks with 2 failed and 2 successful runs. A share `right` of tasks is ordered correctly."""
    out = []

    def add(dataset, method, setting, share, shift=0.0, metric="failure_score", seeds=(0, 1)):
        for t in range(20):
            sign = 1 if t < 20 * share else -1
            for r in range(4):
                failed = r < 2
                out.extend(row("H5", dataset, method, setting, metric, sign * failed + 0.01 * r + shift, s,
                               unit=f"{t}.{r}", cluster=f"t{t}", outcome=failed) for s in seeds)

    add("maadbench", "jepa", f"k={k},order=intact", right)
    add("maadbench", "jepa", f"k={k},order=scrambled", right, scramble)
    for m in A.H5_TRIVIAL:
        add("maadbench", m, f"k={k},order=intact", 0.4, seeds=(None,))
    parts = {"testbed": ("testbed", f"k={k},order=intact", "failure_score"), "misrouted": ("testbed", "order=intact", "misroute_score"),
             "natural": ("aftraj", f"k={k},order=intact,origin=natural", "failure_score"),
             "injected": ("aftraj", f"k={k},order=intact,origin=injected", "failure_score")}
    for name, (dataset, setting, metric) in parts.items():
        add(dataset, "jepa", setting, 0.8 if name in agree else 0.2, metric=metric)
    return out


def write(folder, rows=(), runs=(), ceiling=None, frozen=FROZEN, exclusions=()):
    folder.mkdir(parents=True, exist_ok=True)
    for name, records in (("results.jsonl", rows), ("runs.jsonl", runs), ("ceiling_runs.jsonl", ceiling or ceiling_runs()),
                          ("exclusions.jsonl", exclusions)):
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in records))
    (folder / "frozen.json").write_text(json.dumps(frozen))
    return folder


def judge(folder, name=None, **parts):
    results = A.aggregate(write(folder, **parts), n_boot=1_000)
    return results[name] if name else results


def missing(verdict, *words):
    assert verdict.verdict == A.NO_VERDICT
    text = " ".join(verdict.notes)
    assert all(w in text for w in words), text


# ---------------------------------------------------------------- whole folder


def test_everything_supported_and_stamped(tmp_path):
    results = judge(tmp_path, rows=h2_rows() + h3_rows() + h4_rows() + h5_rows(), runs=h1_runs())
    assert list(results) == ["Ceiling check", "H0", "H1", "H2", "H3", "H4", "H5"]
    assert [results[h].verdict for h in ("H1", "H2", "H3", "H4", "H5")] == ["supported"] * 5
    assert results["H0"].verdict == "not retained"
    text = (tmp_path / "summary.md").read_text()
    assert text.count(A.STAMP) == 2 and "SECONDARY OR EXPLORATORY" in text
    for name, v in results.items():
        assert text.count(f"- **{name}: {v.verdict}.**") == 1


def test_results_folder_is_not_stamped_and_drops_rows_from_other_splits(tmp_path):
    rows = [{**r, "split": "val"} for r in h4_rows()]
    folder = write(tmp_path / "results", rows=rows)
    out = A.aggregate(folder, results_root=folder, n_boot=1_000)
    text = (folder / "summary.md").read_text()
    assert A.STAMP not in text and "whose `split` is not `test`" in text
    assert out["H4"].verdict == A.NO_VERDICT
    assert judge(tmp_path / "dev", "H4", rows=rows).verdict == "supported"


def test_empty_folder_gives_no_verdict(tmp_path):
    results = A.aggregate(tmp_path, n_boot=100)
    assert {v.verdict for v in results.values()} == {A.NO_VERDICT}


# ---------------------------------------------------------------- ceiling and H1


def test_ceiling(tmp_path):
    v = judge(tmp_path / "a", "Ceiling check")
    assert v.verdict == "at least 5%" and v.facts["half_median"] == pytest.approx(0.1)
    assert v.table[0]["speed-up bound 1/(1-p)"] == "1.250"
    low = judge(tmp_path / "b", ceiling=ceiling_runs(0.04), runs=h1_runs(), frozen={**FROZEN, "h1_time_margin": 0.02})
    assert low["Ceiling check"].verdict.startswith("under 5%")
    assert low["H1"].verdict == "not supported" and "unreachable" in low["H1"].reason


@pytest.mark.parametrize("runs, verdict, words", [
    (dict(), "supported", "non-inferior"),
    (dict(lost=20), "not supported", "inferior"),
    (dict(ours_seconds=9.5), "not supported", "not met"),
    (dict(ours_seconds=9.0), "supported", "met"),  # R equals M exactly: "at least"
    (dict(noisy=True), "inconclusive", "inconclusive"),
    (dict(noisy=True, ours_seconds=11), "not supported", "not met"),
])
def test_h1(tmp_path, runs, verdict, words):
    v = judge(tmp_path, "H1", runs=h1_runs(**runs))
    assert v.verdict == verdict and words in v.reason
    assert v.secondary[0]["analysis"] == "success at a 5-point margin"


def test_h1_holm_can_only_weaken(tmp_path, monkeypatch):
    monkeypatch.setattr(A.S, "one_sided_p", lambda *a, **k: 0.04)  # both pass at 0.05, Holm gives 0.08
    v = judge(tmp_path, "H1", runs=h1_runs())
    assert v.verdict == "inconclusive" and "Without it the verdict would be: supported" in " ".join(v.notes)


def test_h1_refuses(tmp_path):
    runs = h1_runs()
    missing(judge(tmp_path / "a", "H1", runs=[r for r in runs if r["router"] == "jepa"]), "no runs with router `llm_supervisor`")
    missing(judge(tmp_path / "b", "H1", runs=runs[1:]), "jepa, task t0: 1 runs, expected 2")
    missing(judge(tmp_path / "c", "H1", runs=[r for r in runs if r["task_id"] != "t3"]), "39 tasks, expected 40")
    missing(judge(tmp_path / "d", "H1", runs=[{**runs[0], "success": None}, *runs[1:]]), "no success")
    missing(judge(tmp_path / "e", "H1", runs=runs, frozen={**FROZEN, "h1_time_margin": None}), "h1_time_margin")
    missing(judge(tmp_path / "f", "H1", runs=runs, frozen={**FROZEN, "h1_time_margin": 0.05}), "not half")
    missing(judge(tmp_path / "g", "H1", runs=[*runs, runs[0]]), "occurs 2 times")


def test_excluded_task_is_dropped_from_both_routers_and_reported(tmp_path):
    runs = [r for r in h1_runs() if not (r["task_id"] == "t3" and r["router"] == "jepa")]
    v = judge(tmp_path, "H1", runs=runs, exclusions=[{"task_id": "t3", "reason": "server crash, twice"}])
    assert v.verdict == "supported" and v.notes[0].startswith("39 tasks")
    assert "t3: server crash, twice" in (tmp_path / "summary.md").read_text()


# ---------------------------------------------------------------- H2 and H0


@pytest.mark.parametrize("gains, verdict", [
    ((0.2, 0.2), "supported"), ((0.2, 0.0), "partly supported"), ((-0.1, 0.2), "partly supported"),
    ((0.0, 0.0), "not supported"), ((-0.2, -0.2), "not supported"),
])
def test_h2(tmp_path, gains, verdict):
    assert judge(tmp_path, "H2", rows=h2_rows(*gains)).verdict == verdict


def test_h2_one_failed_comparator_fails_its_setting(tmp_path):
    ours = {(r["setting"], r["unit"], r["seed"]): r["value"] for r in h2_rows() if r["method"] == "jepa"}
    rows = [{**r, "value": ours[r["setting"], r["unit"], r["seed"]]} if r["method"] == "gbt" and r["setting"] == "train=8" else r
            for r in h2_rows()]
    v = judge(tmp_path, "H2", rows=rows)
    assert v.verdict == "partly supported" and "7 of 8" in v.reason


def test_h2_weights_decisions(tmp_path):
    v = judge(tmp_path, "H2", rows=h2_rows())
    weight, value = np.array([1 + t % 3 for t in range(40)]), np.array([0.7 + 0.01 * (t % 7) for t in range(40)])
    assert v.table[0]["ours"] == A.pct((weight * value).sum() / weight.sum())


def test_h2_controls_void_and_missing(tmp_path):
    v = judge(tmp_path / "a", "H2", rows=h2_rows(controls=0.0))
    assert v.verdict == "supported" and "not attributed to learned dynamics" in " ".join(v.notes)
    void = [{**r, "collapsed": True, "value": None} if r["method"] == "masked_pretrain" and r["setting"] == "train=8" else r
            for r in h2_rows()]
    v = judge(tmp_path / "b", "H2", rows=void)
    assert v.verdict == "partly supported"
    assert "Void (collapsed) runs: 2." in (tmp_path / "b" / "summary.md").read_text()
    missing(judge(tmp_path / "c", "H2", rows=[r for r in h2_rows() if r["method"] != "logreg"]), "`logreg`, train=all")
    missing(judge(tmp_path / "d", "H2", rows=h2_rows()[1:]), "seeds missing")
    missing(judge(tmp_path / "e", "H2", rows=[r for r in h2_rows() if r["method"] != "gbt" or r["unit"] != "t5"]), "same decisions")


def test_h0(tmp_path):
    retained = judge(tmp_path / "a", "H0", rows=h2_rows(0.2, 0.0), runs=h1_runs(noisy=True))
    assert retained.verdict == "retained" and "partly supported" in retained.reason
    assert judge(tmp_path / "b", "H0", rows=h2_rows()).verdict == "not retained"  # H2 alone is enough
    missing(judge(tmp_path / "c", "H0", rows=h2_rows(0, 0)), "H1")


# ---------------------------------------------------------------- H3 and H4


@pytest.mark.parametrize("gains, verdict", [
    (dict(), "supported"), (dict(g2017=0.0), "partly supported"), (dict(g2012=0.0, g2017=-0.05), "not supported"),
    (dict(g2012=0.015, g2017=0.015), "not supported"),  # reliable but under 0.02
    (dict(noise=0.04), "not supported"),  # large but not reliable
    (dict(g2012=0.02, g2017=0.02, noise=0.001), "supported"),  # "at least 0.02"
])
def test_h3(tmp_path, gains, verdict):
    assert judge(tmp_path, "H3", rows=h3_rows(**gains)).verdict == verdict


def test_h3_reports_when_holm_decides(tmp_path):
    # all four cells: t = 3.16 on 4 degrees of freedom, p = 0.034, Holm p = 0.136
    v = judge(tmp_path, "H3", rows=h3_rows(0.05, 0.05, 0.05 / 3.1623 * 5**0.5 / 2.5**0.5))
    assert v.verdict == "not supported"
    assert "With unadjusted intervals alone it would be: supported" in " ".join(v.notes)


def test_h3_refuses_and_handles_void_seeds(tmp_path):
    rows = h3_rows()
    missing(judge(tmp_path / "a", "H3", rows=[r for r in rows if r["seed"] != 4]), "seed 4: 0 of 3")
    missing(judge(tmp_path / "b", "H3", rows=[*rows, rows[0]]), "duplicate")
    missing(judge(tmp_path / "c", "H3", rows=[{**rows[0], "value": None}, *rows[1:]]), "no value")
    void = [{**r, "collapsed": True, "value": None} if r["method"] == "jepa_probe" and r["seed"] == 2 and r["dataset"] == "bpic2012"
            else r for r in rows]
    v = judge(tmp_path / "d", "H3", rows=void)
    assert v.verdict == "partly supported" and v.table[0]["passes"] == "VOID seeds [2]"


def test_h3_two_level_analysis_is_secondary(tmp_path):
    extra = [{**r, "setting": f"{r['setting']},draw={d}"} for r in h3_rows() for d in range(10)]
    v = judge(tmp_path, "H3", rows=h3_rows() + extra)
    assert v.verdict == "supported" and len(v.secondary) == 4
    assert v.secondary[0]["mean difference"] == "+0.0500"


@pytest.mark.parametrize("gains, verdict", [((0.01, 0.01), "supported"), ((0.01, 0.0), "not supported"), ((-0.01, -0.01), "not supported")])
def test_h4(tmp_path, gains, verdict):
    assert judge(tmp_path, "H4", rows=h4_rows(*gains)).verdict == verdict


# ---------------------------------------------------------------- H5


@pytest.mark.parametrize("parts, verdict, words", [
    (dict(), "supported", "no secondary dataset disagrees"),
    (dict(agree=("testbed", "natural", "injected")), "partly supported", "misrouted steps"),
    (dict(agree=()), "partly supported", "aftraj, natural failures"),
    (dict(right=0.5), "not supported", "interval above 0.5"),
    (dict(right=0.1), "not supported", "interval above 0.5"),  # excludes 0.5 on the wrong side
    (dict(scramble=0.0), "not supported", "scrambled order"),
])
def test_h5(tmp_path, parts, verdict, words):
    v = judge(tmp_path, "H5", rows=h5_rows(**parts))
    assert v.verdict == verdict and words in v.reason


def test_h5_must_beat_every_trivial_baseline(tmp_path):
    ours = {(r["unit"]): r["value"] for r in h5_rows() if r["dataset"] == "maadbench" and r["method"] == "jepa" and "intact" in r["setting"]}
    rows = [{**r, "value": ours[r["unit"]]} if r["method"] == "text_length" else r for r in h5_rows()]
    v = judge(tmp_path, "H5", rows=rows)
    assert v.verdict == "not supported" and v.reason == "failed: beats every trivial baseline"


def test_h5_refuses(tmp_path):
    rows = h5_rows()
    missing(judge(tmp_path / "a", "H5", rows=[r for r in rows if r["method"] != "mahalanobis"]), "`mahalanobis`")
    missing(judge(tmp_path / "b", "H5", rows=[r for r in rows if "scrambled" not in r["setting"]]), "order=scrambled")
    missing(judge(tmp_path / "c", "H5", rows=[r for r in rows if r["dataset"] != "aftraj"]), "origin=natural")
    missing(judge(tmp_path / "d", "H5", rows=rows, frozen={**FROZEN, "h5_k": 5}), "at most 4")
    missing(judge(tmp_path / "e", "H5", rows=rows, frozen={**FROZEN, "h5_runs": 81}), "expected 81")


def test_h5_void_seed(tmp_path):
    rows = [{**r, "collapsed": True, "value": None} if r["dataset"] == "maadbench" and r["method"] == "jepa" and r["seed"] == 1 else r
            for r in h5_rows()]
    v = judge(tmp_path, "H5", rows=rows)
    assert v.verdict == "not supported" and v.reason == "failed: no void seed"
