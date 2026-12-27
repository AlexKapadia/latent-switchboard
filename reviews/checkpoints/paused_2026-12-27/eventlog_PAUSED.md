# Event-log study: paused

Paused on 2026-12-27 at 20:56 CET at the author's request. Nothing of this study is running.

## Where the search stands

- 34 of 432 search runs are complete. Each has all its rows in `results.jsonl` and one record in `details.jsonl`; no failures. 0 of the later stages have run, so no configuration is selected.
- Four runs were in progress and were stopped, inferred from the queue order (the log does not name running jobs). All BPI 2017, configuration 8: `jepa_shuffled_target`, `regulariser_only` and `jepa_sigreg` (input `ids`, 10% labels) and `supervised_scratch` (input `text`, 100% labels). They left no result row and no saved encoder, so they will run again from the start.
- **Resuming is safe.** A run is skipped only if its key is in `results.jsonl`, and rows are written only after a run ends. The key covers log, source, input, arm, configuration, seed, fraction and training settings. Do not change `training`, `overrides` or the search files in `configs/eventlog/` first, or finished runs will be repeated under new keys.
- `results.jsonl` and `details.jsonl` also hold the 47 finished timing runs (`stage: timing`). They are not search runs; every reader filters by stage.

## How to resume

Check first that the laptop has room (`STATE.md` rule). The runner also waits by itself (`machine` in `configs/eventlog/protocol.yaml`: load at most 12, free memory at least 20%, swap at most 90% used, nice 10; 4 workers). From the repository root:

    # 1. install the staged runner while nothing is running (adds the stages `verify` and more diagnostics)
    cp runs/dev_eventlog/staged/run_eventlog.py scripts/run_eventlog.py
    # 2. resume the search
    uv run python scripts/run_eventlog.py search >> runs/dev_eventlog/search.log 2>&1
    # 3. all later stages (may be started beside step 2; it waits for the search to end)
    bash runs/dev_eventlog/staged/later_stages.sh

The staged runner used to be only in a temporary folder; `runs/dev_eventlog/staged/` is now the copy to use. `runs/` is not committed to git. No file under `src/` needs installing.

## Stages still to run, in order

`later_stages.sh` runs 2 to 6 and stops if 2 or 3 fails. Each is `uv run python scripts/run_eventlog.py STAGE`.

1. `search`: 398 runs left.
2. `verify`: reruns the first finished JEPA, control and BYOL search runs under the final code; every score must be identical. If not, say so and rerun the affected part of the search.
3. `select`: writes `configs/eventlog/selected/`.
4. `final`: seeds 0 to 4, three label fractions, every arm.
5. `length`: diagnostics outside the pre-registered search (`stop_check`: normalised stop for JEPA and BYOL, fixed epochs for all pretraining arms and all four controls, seeds 0 to 2; `length_check`: four times the epochs on BPI 2017).
6. `tables`: writes `runs/dev_eventlog/tables.md`.
7. Not in the script: `process` (next activity and remaining time, 1% and 10% labels, seeds 0 to 2), then `tables` again.
8. Not in the script: `make test`, then write `reports/dev_eventlog.md` and the 500-word report.

`process`, `length` and `tables` have not yet been run on real results.

## File changes during the search (times CET)

The search started at 19:53:57.

| Time | Files | Change |
|---|---|---|
| about 20:02 and 20:06 | `scripts/run_eventlog.py` | added later stages only |
| 20:34:02 | `src/eventjepa/train.py`, `pretrain.py`, `eventlog_experiment.py`, `scripts/run_eventlog.py`, `tests/test_eventlog_experiment.py` | logs target variance; adds stopping rules `normalised` and `fixed`; the default rule is unchanged |

- Of the 34 runs, 18 ended before 20:34:02, 2 were in progress and 14 started after it.
- Workers reload code only when they restart (every 20 runs), so a later start does not mean new code. All four workers were the original processes (started 19:54:03) when stopped, so **all 34 runs used the old `src/` code**. The training logs of the 19 JEPA, control and BYOL runs confirm this (no `target_variance` field). After resuming, runs use the new code.
- Per-run list: `code_change_sides.json`; refresh with `.venv/bin/python runs/dev_eventlog/staged/sides.py`.
- Old and new code gave identical encoder checksums and validation losses after one epoch on BPI 2012 for JEPA, BYOL and the shuffled control: `staged/one_epoch_old_code.txt`, `staged/one_epoch_new_code.txt`.

## What a later session must know

- **Epoch caps:** 15 on BPI 2012 and 5 on BPI 2017 (compute reduction; the pre-registration says up to 50). Patience is 5, so early stopping cannot trigger on BPI 2017, but the lowest validation loss still decides which epoch is kept. Early runs kept epoch 1 or 2 for `jepa_random_predictor` and `jepa_shuffled_target`; compare with controls under fixed epochs too (manager's decision).
- **Compute:** projected upper bound 28.8 one-thread hours, about 7 hours with 4 workers (`projection.json`; it assumes 900 s for boosting on BPI 2017 at 100% labels, which had not finished after more than 12 minutes and used about 2.8 GB).
- **Design choices to list as deviations:** pretraining sees labelled cases only up to the event that reveals the label; one labelled subset, stratified by outcome, serves the three tasks; supervised training uses one encoder with three heads and at least 10 steps per epoch; masked modelling stays causal; H4 pretraining uses only the training part of BPI 2012, with its validation part for stopping.
- **To check:** on BPI 2017, 8,633 training cases' `O_Accepted` events against 6,488 cases labelled accepted: some accepted offers are followed by a later offer event, which then sets the label.
- **Other engineers:** before the load gate existed (19:00 to 19:53) up to 8 workers ran, with orphans for some minutes, while memory was short. GPU timings from then may be affected, and one embedding call at 19:00 overlapped a pilot run.
- The test split has not been used: nothing scored on it, and the confirmatory path has run on synthetic data only.
- The full `make test` has not been run since the code was extended. The study's own tests, `tests/test_eventlog_experiment.py`, passed at 20:57 (44 passed).

## Processes stopped at 20:56

Search: 89097 (shell), 89100 (uv), 89105 (runner), 89218 (resource tracker), 89219 to 89222 (workers). Later stages: 91360 (shell), 91363 (`chain2.sh`). The progress monitor had already expired.
