# Brief for the Stage 0 engineer

You are the Stage 0 engineer on a research project. You work alone and share no context with anyone. The manager will rerun your tests and inspect your outputs, so report honestly: if something is stubbed, flaky or uncertain, say so.

## Goal

A pinned Python environment, a package skeleton, a Makefile, unit tests and a synthetic smoke test that all pass from a clean state.

## Context

The project tests whether a small transformer trained with a Joint-Embedding Predictive Architecture (JEPA) objective on event logs and agent traces learns useful workflow-state embeddings. An event log is a table of (case ID, activity, resource, timestamp). A prototype file was described to us but is lost. Rebuild its function: data loading, time split, JEPA pretraining with an exponential-moving-average (EMA) target encoder and a variance and covariance regulariser, linear probe, baselines, synthetic smoke test. Design decisions will be revisited after the literature review, so keep the code plain and easy to refactor. No real data is used in this stage.

## Where things are

- Repository: `/Users/kapadia/dev/JEPA Multi Agent Orchestration ` (the folder name ends in a space; always quote the path; the Makefile must use relative paths only).
- Python: `uv` is installed; use Python 3.11 (`/opt/homebrew/bin/python3.11`).
- Hardware: Apple M5 Pro, 24 GB memory.

## Files you own

`pyproject.toml`, `uv.lock`, `.python-version`, `Makefile`, `README.md`, `src/eventjepa/**`, `tests/**`, `configs/smoke.yaml`, `scripts/run_experiment.py`, `scripts/check_smoke.py`, `data/README.md`.

Do not touch anything else, in particular `literature/`, `briefs/`, `STATE.md`, `LOG.md`, `MASTER_PROMPT.md`, `CLAUDE.md`, `.gitignore`. Run no git commands that change state (other agents are writing in the repository at the same time; the manager commits). `git rev-parse` inside the run script is fine.

## Environment

- `pyproject.toml` with exact pins (`==`) for direct dependencies, and a committed `uv.lock`.
- Dependencies: torch (default macOS wheel), numpy, pandas, scipy, scikit-learn, pyyaml, pm4py, matplotlib, pytest, hypothesis. For gradient-boosted trees try lightgbm; if it fails to import (it may need `libomp`), do not install system packages, and use scikit-learn's `HistGradientBoostingClassifier` instead. Say which you used.
- No author email anywhere. No telemetry.

## Package specification (`src/eventjepa/`)

`data.py`
- Canonical event-log frame: columns `case_id`, `activity`, `resource`, `timestamp`, plus a per-case binary `outcome` where available.
- `make_synthetic_log(n_cases, seed, ...)`: a hidden case type drives a Markov chain over activities, the choice of resource, the gaps between events, and a noisy binary outcome. Case start times are spread over a period so that a time split means something. Deterministic given the seed.
- `load_xes(path)`: reads an XES file with pm4py into the canonical frame. Test it on a tiny XES file created inside the test.
- Temporal split of cases into train, validation and test by case start time, with configurable fractions. Strict mode drops training cases that have any event after the split time (a leakage control). Document the behaviour.
- Vocabulary for activities and resources built on the training split only, with an unknown-token id.
- Prefix extraction: the prefix of length k of a case uses only its first k events. Token features: activity id, resource id, log time since the previous event, log time since case start.

`model.py`
- A small causal transformer encoder giving one state embedding per position. Width (default 64), depth (default 2), heads and dropout configurable.
- A predictor that maps the state embedding at position t (optionally with the ids of the next activity and resource as an "action", behind a flag) and a horizon h to the predicted embedding at t+h.

`objectives.py` (each a small pure function, separately testable)
- JEPA prediction loss: mean squared error between the predictor output and the stop-gradient target-encoder embedding of the future position.
- EMA update: `target = tau * target + (1 - tau) * online`.
- Variance penalty: mean over dimensions of `max(0, 1 - std_j)`, where `std_j = sqrt(var_j + eps)`.
- Covariance penalty: sum of squared off-diagonal entries of the embedding covariance, divided by the width.
- `embedding_std(z)` for collapse logging and `participation_ratio(z)` (squared trace of the covariance divided by the trace of its square).

`probe.py`
- Linear probe on the frozen encoder: logistic regression (scikit-learn) on the last-position embedding, fitted on a given fraction of training labels, regularisation strength chosen on validation, AUC reported on test.

`baselines.py`
- Majority class. Random frozen encoder plus linear probe. The same transformer trained from scratch with supervision on the labelled fraction. Gradient-boosted trees on aggregated prefix features.

`metrics.py`
- AUC (returns NaN when only one class is present), accuracy, and helpers.

`router.py`
- Interface only: a `Router` protocol with `route(state, candidates)` returning a decision record, plus `RandomRouter` and `RoundRobinRouter` as floor baselines. Do not implement a JEPA router; its design is deferred.

## Run script, configuration and results

- `scripts/run_experiment.py --config configs/<name>.yaml`: loads the YAML, seeds everything, runs the pipeline, and appends one JSON line per (method, setting, metric) with fields `config_hash` (SHA-256 of the canonical YAML), `git_commit` (from `git rev-parse HEAD`, with `-dirty` when the tree is dirty, or `nogit`), `seed`, `dataset`, `method`, `setting`, `metric`, `value`, and also `timestamp`, `wall_seconds`, `device`, `collapsed`.
- The smoke configuration writes to `runs/smoke/results.jsonl`. The `results/` folder is reserved for real runs; never write synthetic rows there.
- Per-epoch training log in `runs/<name>/train_log.jsonl`: loss terms, minimum and mean embedding standard deviation, participation ratio.
- A run whose mean embedding standard deviation falls below a configurable threshold is marked `collapsed: true`.
- Device option `auto | cpu | mps`; the smoke test uses CPU for determinism.

## Makefile

Targets: `test`, `smoke`, `experiments`, `figures`, `lean`, `refs`, `paper`, `all`. `test` runs `uv run pytest -q`. `smoke` runs the smoke configuration and then `scripts/check_smoke.py`. Targets that are not implemented yet must print "not implemented yet (Stage N)" and exit non-zero. They must never pass silently. `all` chains every target.

## Tests (pytest, with hypothesis where it fits)

- A prefix contains no future events (property test).
- Temporal split: the latest training case start is not after the earliest test case start; in strict mode no training event is after the split time.
- Vocabulary is built from training data only.
- Shuffled labels give chance-level AUC on synthetic data.
- EMA update equals the formula, lies between its two inputs elementwise, leaves the target unchanged at tau = 1 and copies the online weights at tau = 0.
- Variance penalty is non-negative; it is zero when every dimension has standard deviation at least 1; it is positive when some dimension has standard deviation below 1.
- A constant encoder gives zero prediction loss when there is no regulariser.
- AUC is unchanged by strictly increasing transforms of the scores (property test).
- Determinism: the same seed gives identical result values on CPU.
- Result rows have the required fields.
- The collapse detector flags a constant embedding.
- The synthetic generator is deterministic and its outcome depends on the hidden case type.

## Smoke check (`scripts/check_smoke.py`)

Asserts that the pipeline completed, that no run collapsed, that the JEPA linear-probe AUC on synthetic data is above 0.6, and that the shuffled-label AUC is within 0.1 of 0.5. It does not assert that JEPA beats any baseline. It prints a small table of method against AUC.

## Budgets

`make test` under about 2 minutes and `make smoke` under about 3 minutes on CPU.

## Definition of done

From a clean state (`rm -rf .venv && uv sync`), `make test` and `make smoke` both pass.

## Report back (at most 400 words)

Pinned versions; number of tests and run time; the smoke table exactly as printed; every deviation from this brief and the reason; anything you are not sure is correct.
