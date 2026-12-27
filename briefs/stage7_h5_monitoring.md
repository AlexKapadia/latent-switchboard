# Brief for the experiment engineer: failure monitoring on public agent traces, development phase (H5)

You are an experiment engineer on a research project. You work alone and share no context with anyone. The manager will rerun your tests and inspect your outputs. Report honestly: the project wants to know what is true, and a result where our method loses is as useful as one where it wins. In this task you must not read the test split at all.

## The hypothesis

H5: "JEPA prediction error over the early part of a workflow flags failed runs and misrouted steps." Here we test the first half on a public dataset: is the prediction error of a JEPA world model, computed on the first few steps of a multi-agent run, higher for runs that go on to fail than for runs of the same task that succeed?

## Read first

- `PREREGISTRATION.md` sections 4, 8, 9 (H5), 11 and 12.1. Section 12.1 is binding and was fixed before any model saw the traces.
- `data/TRACES.md` (all of it, above all "Known problems"), `testbed/TRACE_SCHEMA.md`, `src/eventjepa/traces.py` (see `MODEL_INPUT_FIELDS`), `data/stats/traces_maadbench.json`.
- `src/eventjepa/model.py` and `objectives.py` for the existing encoder, predictor, EMA update and VICReg penalties. Another engineer is extending those two files right now for a different study. **Do not edit them.** Import from them, and put anything new in your own files.
- `literature/topics/t7_trace_monitoring.md` (questions and answers) and `literature/topics/t4_jepa.md` section 5 for the formulae.

## Where things are

- Repository: `/Users/kapadia/dev/JEPA Multi Agent Orchestration ` (the folder name ends in a space; always quote the path). Python through `uv run`.
- Data: `data/processed/traces/maadbench/runs.jsonl` and `steps.jsonl` (5,200 runs, 43,117 steps, four agents: observer, item_manager, clue_solver, planner). Split: `configs/splits/maadbench.json` (69 training rooms, 16 validation rooms, 115 test rooms; rooms are `task_group`).
- Hardware: Apple M5 Pro, 24 GB. **Use the CPU only, with at most 4 threads** (`torch.set_num_threads(4)`). The GPU and the Ollama server on port 11434 belong to another engineer's timing measurements: do not call that server, and do not start another.
- Text embeddings: `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, about 90 MB) through the `sentence-transformers` package on the CPU. The package is already installed and pinned (`sentence-transformers` 6.3.0 in `uv.lock`); do not run `uv add` or `uv sync`, because another engineer is using the same environment. Record the model revision hash, embed each step's `content` once (training and validation rooms only), and cache the vectors under `data/processed/embeddings/maadbench/`. State the truncation length. This download is free and small; log its size in your report. Use the client name `research-data-script/0.1` if you make any web request of your own; send no personal names or email addresses.

## Files you own

`src/eventjepa/monitor.py` (new), `scripts/run_monitor.py`, `configs/monitor/**`, `tests/test_monitor_*.py`, `reports/dev_monitor.md`. Touch nothing else, including `pyproject.toml` and `uv.lock`. No git commands that change state. Development outputs go to `runs/dev_monitor/`. Never write to `results/`.

## Guard on the test split

Your loader takes the split file and refuses to return any run or step of a test room unless called with an explicit `confirmatory=True` argument, which also requires a configuration under `configs/final/` and appends a line to `results/TEST_ACCESS.md`. Implement and unit-test the guard (with a tiny fake split), but **never call the confirmatory path on the real data**. Embeddings are computed for training and validation rooms only.

## What to build

1. **State and model.** A run is a sequence of steps. Each step has an acting agent (learned embedding), an action type (learned embedding) and its text content (frozen text embedding plus a learned projection). A small causal transformer encoder f gives z_t after step t. A predictor g(z_t, a_{t+1}) predicts the target embedding of the state after the next step, given which agent acts next. The target comes from an EMA copy of the encoder with stop-gradient. Loss: mean squared prediction error plus VICReg variance and covariance penalties. Train on **successful runs of training rooms only**. Log embedding standard deviation and participation ratio every epoch; a run with mean embedding standard deviation below 0.05 is void.
2. **Score.** For a run, the mean prediction error over the transitions inside its first k steps. Higher should mean "more likely to fail". k is in {2, 3, 4}; never use a step after the fourth for scoring. Remove nothing else from the input beyond what the converter already dropped.
3. **Test statistic.** Within-task AUROC: over pairs of runs of the same `task_id` with different outcomes, the share of pairs in which the failed run has the higher score (ties count one half). Interval by bootstrap over tasks (2,000 resamples in development). Also report the pooled AUROC as secondary.
4. **Baselines on the same prefix**, same statistic: random score; order-1 Markov surprise of the agent sequence (fitted on successful training runs); Mahalanobis distance of the prefix's mean text embedding from the successful training runs' distribution (with shrinkage); text length of the prefix; and the learned comparator: a next-step embedding predictor trained without the EMA target encoder (it regresses the frozen text embedding of the next step directly).
5. **Controls for our method:** predictor frozen at random initialisation; targets shuffled within the batch; and the scrambled-order check (the score on step-permuted prefixes should exceed the score on intact ones; report the share of runs for which it does).
6. **Reference, not a baseline:** a supervised probe (logistic regression on the prefix's mean text embedding, trained on training-room outcomes), to show how much outcome signal the first k steps contain at all.

## Protocol

- Development data are the training and validation rooms. Validation has only 16 rooms, so do model selection by grouped cross-validation over the 85 development rooms (5 folds, rooms linked by a clue problem stay in one fold; the split file lists rooms, and `notes.clue_problem_ids` in `runs.jsonl` gives the links; reading `notes` for this purpose is allowed, feeding it to a model is not).
- Search: at most 12 configurations drawn at random with seed 20261227 from: width {32, 64, 128}, depth {2, 4}, heads 4, dropout {0, 0.1}, learning rate {3e-4, 1e-3}, EMA rate {0.99, 0.996}, VICReg weights (prediction, variance, covariance) {(25, 25, 1), (1, 1, 0.04)}, up to 100 epochs with early stopping on held-out prediction loss of successful runs. The comparator gets the same number of configurations. Select the configuration and k by cross-validated within-task AUROC. Then run the selected configuration with seeds 0 to 4 and report mean and spread.
- Pre-specified sensitivity analyses, on development data now and on test data later: excluding runs in which a model call timed out; per clue domain (gsm-hard, livecodebench); per worker model.
- Report how many development tasks have mixed outcomes and how many pairs they give, so that the precision of every number is clear.
- Every run appends rows to `runs/dev_monitor/results.jsonl` (config hash, git commit, seed, method, k, metric, value, n_tasks, n_pairs, split or fold, wall seconds, collapsed).

## Tests (pytest)

- The loader's guard raises for test rooms; no test room appears in any cache file.
- `notes`, `success`, `failure_origin`, `step_label`, `run_id` and `task_id` never reach a model input (check the tensors' provenance by construction, and test the feature builder with a run whose labels are flipped: features must be identical).
- The score of a run depends only on its first k steps: appending or changing later steps leaves it unchanged.
- Within-task AUROC is 1 for a perfect score, 0.5 for a constant score, and invariant to a strictly increasing transform.
- On a tiny synthetic dataset where failed runs follow a different transition pattern, the JEPA score reaches a within-task AUROC above 0.8, and with shuffled outcomes about 0.5.
- The grouped folds never split a set of linked rooms.

## Budget

Time one configuration first and write the projected total in your report. Aim for at most about two hours of compute. If the projection is higher, reduce epochs first and say so.

## Deliverables

1. Code and tests; `uv run pytest -q tests/test_monitor_*.py` green, and the full `make test` green.
2. `configs/monitor/selected/*.yaml`: the selected configuration of our method, the comparator and each baseline, and the selected k, ready for the manager to freeze.
3. `reports/dev_monitor.md`: what was run, timing, the development table (every method, every k, mean and interval), the search table (all configurations), the controls, the sensitivity analyses, collapse diagnostics, deviations, and anything that looks wrong. State plainly whether the JEPA score beats chance, beats each trivial baseline, and beats the learned comparator on development data. No test numbers.

## Report back (at most 400 words)

Compute used; the development table for the selected k; where the JEPA score stands against chance, each baseline, the comparator, its own controls and the supervised reference; the scrambled-order check; void runs; every deviation; and anything you suspect is a bug or a leak.
