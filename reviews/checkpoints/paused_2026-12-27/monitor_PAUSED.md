# Paused: H5 monitoring diagnosis

Paused 2026-12-27, 20:57 CET, on the author's request. The earlier development study (`reports/dev_monitor.md`) is finished and unaffected. `reports/dev_monitor_diagnosis.md` has **not** been written. Development rooms only; no test room was read.

## Status of the six steps

| Step | Status |
|---|---|
| 1 Code audit | **Complete.** All checks passed, no bug found. `tests/test_monitor_audit.py` |
| 2 Training length | **Runs complete**: 30 of 30 fits (2 methods, 3 seeds, 5 folds, 200 epochs, snapshots at 10, 25, 50, 100, 200). Tables with intervals not yet made |
| 3 Score definitions | **Partial.** Scores are stored in the step 2 files and the point values are below. Fold stability not computed |
| 4 Target space | **Not run.** Code written, never executed |
| 5 Amount of data | **Not run** (0 fits) |
| 6 Search and EMA rate | **Not run** (0 fits) |

No run was in flight at the pause. All 30 job files were opened and are valid; no partial file exists.

## Results so far

Files: `runs/dev_monitor/diagnosis/length_summary.txt` (summary), `runs/dev_monitor/diagnosis/jobs/*.npz` (scores, per-epoch history, predictor quality) and `*.pt` (weights at each snapshot).

**Step 1, complete.** Test names in `tests/test_monitor_audit.py`:

| Check | Result | Test |
|---|---|---|
| Target encoder gets no gradient | passed | `test_target_gets_no_gradient` |
| EMA update once per optimiser step, correct formula | passed | `test_target_is_updated_by_ema_once_per_optimiser_step` |
| Both encoders in eval mode when scoring | passed | `test_both_encoders_have_dropout_off_when_scoring` |
| Causal mask hides later steps | passed | `test_causal_mask_hides_later_steps` |
| Padding masked in loss and score | passed | `test_padding_is_masked_in_loss_and_score` |
| Predictor receives the next agent | passed | `test_predictor_receives_the_next_agent` |
| Score equals the training loss | passed | `test_score_equals_the_training_loss` |
| Scores comparable across run lengths | passed | `test_scores_are_comparable_across_run_lengths` |
| Text projection trained and kept until scoring | passed | `test_text_projection_is_trained_and_survives_until_scoring` |

**Step 2, runs complete.** Within-task AUROC at k = 3, mean of 3 seeds. "Error" is held-out squared error over target variance, all transitions.

| Method | Epochs | AUROC | Predictor error | Copy current | Mean target | Mean target per position and next agent |
|---|---|---|---|---|---|---|
| JEPA | 10 | 0.620 | 0.365 | 2.155 | 1.018 | 0.400 |
| JEPA | 25 | 0.631 | 0.395 | 1.807 | 1.035 | 0.585 |
| JEPA | 50 | 0.631 | 0.487 | 1.486 | 1.050 | 0.795 |
| JEPA | 100 | 0.623 | 0.551 | 1.412 | 1.050 | 0.887 |
| JEPA | 200 | 0.616 | 0.619 | 1.405 | 1.048 | 0.907 |
| Comparator | 10 | 0.638 | 0.721 | 1.685 | 1.024 | 0.699 |
| Comparator | 25 | 0.663 | 0.519 | 1.685 | 1.024 | 0.699 |
| Comparator | 50 | 0.684 | 0.481 | 1.685 | 1.024 | 0.699 |
| Comparator | 100 | 0.673 | 0.493 | 1.685 | 1.024 | 0.699 |
| Comparator | 200 | 0.648 | 0.526 | 1.685 | 1.024 | 0.699 |

- Longer training does not close the gap. JEPA stays between 0.616 and 0.631.
- The predictor beats copying and the mean target at every length. At 10 epochs it is only slightly better than the mean target per position and role.
- Length by normalised held-out loss (the manager's rule): JEPA 10, comparator 50. Gap -0.064, 95% over tasks [-0.118, -0.008], over rooms [-0.119, -0.005].
- Length by the added "skill" rule: 50 for both. Gap -0.053, tasks [-0.112, 0.009], rooms [-0.108, 0.003].

**Step 3, partial.** Point values only, k = 3:

| Method, epochs | MSE | Standardised | Cosine | Last transition | Maximum |
|---|---|---|---|---|---|
| JEPA, 10 | 0.620 | 0.625 | 0.612 | 0.619 | 0.581 |
| JEPA, 50 | 0.631 | 0.633 | 0.629 | 0.628 | 0.625 |
| Comparator, 50 | 0.684 | 0.696 | 0.694 | 0.640 | 0.671 |

## Resume

From the repository root, quoting the path. The stages must run in this order. Finished jobs are skipped.

```
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
D=runs/dev_monitor/diagnosis
nohup nice -n 15 uv run --no-sync python scripts/diagnose_monitor.py data    > $D/data.log 2>&1 &     # step 5, 60 fits
nohup nice -n 15 uv run --no-sync python scripts/diagnose_monitor.py search  > $D/search.log 2>&1 &   # step 6, 140 fits; start after data
nohup nice -n 15 uv run --no-sync python scripts/diagnose_monitor.py analyse > $D/analyse.log 2>&1 &  # steps 2, 3, 4 and all tables; needs data and search
```

`analyse` writes `runs/dev_monitor/diagnosis/diagnosis.json`. Then write `reports/dev_monitor_diagnosis.md`.

## Variants tried so far

- Planned: 5 training lengths for each of 2 methods (10), and 5 score definitions at each of them (50 method, length and score combinations, 10 of which are the plain MSE).
- Added by the engineer: the "skill" rule for choosing the length; the "mean target per position and next agent" predictor; AUROC at k = 2 and 4.
- From the first study: 12 configurations per method, 2 controls, and the normalised early-stopping diagnostic.

## What a later session must know

- **The normalised held-out loss is a flawed guide to length for JEPA.** Its targets change during training; early ones are mostly position and role and so are easy to predict. This is why the skill rule was added. It was added after the JEPA AUROC values by length had been seen. Report both rules.
- The `analyse` stage has never run end to end; expect small bugs.
- The runner uses 3 single-thread workers and waits by itself while load is above 12 or swap grows by 50 MB in 15 s. Step 2 took 1,820 s including waits.
- A job counts as finished when its `.npz` exists. After any forced stop, check that the newest `.npz` opens; delete it if it does not.
- `chain.sh`, which should have started the later stages, was not running at the pause and had started none of them. The cause is unknown. Start the stages by hand.
- `src/eventjepa/monitor.py` gained `score_definitions` and the optional `on_epoch` argument of `fit_monitor`.
- Own tests at the pause: 37 passed (`tests/test_monitor_*.py`).
- `configs/monitor/selected_v2/` was not created: no fix has closed the gap.
