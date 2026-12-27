# H5 failure monitoring on MAADBench-Full: development phase

Training and validation rooms only (85 rooms, 2,210 runs, 1,539 failed). No test room was read, embedded or scored. Every number comes from `runs/dev_monitor/` (`analysis.json`, `search.json`, `tables.md`), written by `scripts/run_monitor.py`. All tables are at the end.

## Result in short

Selected prefix: k = 3 (two transitions). Precision: 123 of 850 development tasks have mixed outcomes and give 246 pairs, in 54 rooms. Intervals are 95% bootstraps over tasks; the room-level intervals (pre-registration 12.2) are nearly identical and are in the tables.

| Question, k = 3 | Answer on development data |
|---|---|
| JEPA score above chance? | **Yes, weakly.** Within-task AUROC 0.615 [0.559, 0.668], mean of 5 seeds (SD 0.017). About 0.60 once the choice of configuration and k is accounted for (see Selection) |
| Above order-1 Markov surprise? | **Yes**, +0.119 [0.063, 0.172]. Markov is constant within a task (244 of 246 pairs tied), so this is the same as beating 0.5 |
| Above Mahalanobis distance? | **Yes** at k = 3, +0.113 [0.024, 0.195]. **No** at k = 4, where Mahalanobis scores 0.593 and JEPA 0.523 |
| Above text length? | **Not established**, +0.068 [-0.012, 0.153] |
| Above random? | Yes, but the +0.155 overstates it: our five random draws are unlucky (see Anomalies). Compare with 0.5 |
| Above the learned comparator without the target encoder? | **No. It loses**: 0.615 against 0.673, difference -0.058 [-0.106, -0.007]. At k = 4 the loss is -0.140 [-0.201, -0.076] |
| Above its own controls? | Yes at k = 3: +0.059 [0.015, 0.101] over the frozen random predictor, +0.096 [0.049, 0.145] over shuffled targets. At k = 4 the frozen predictor has the higher estimate |
| Against the supervised reference (0.604)? | No detectable difference, +0.011 [-0.060, 0.084] |
| Holds without runs that had a timed-out call? | **No.** 0.535 [0.466, 0.601] on 139 pairs |

By the section 9 and 12.2 rule (interval above zero against each trivial baseline), the JEPA score **would not pass** on these data, because of text length.

**What the signal seems to be.** Much of it is service faults, not reasoning errors. A timed-out call leaves the text `LLM call timed out` in the step. A bare flag for that text within the first three steps scores 0.571 [0.537, 0.608] by itself, and the JEPA score is not reliably better than the flag: +0.044 [-0.013, 0.103]. With timed-out runs excluded, every method's interval includes 0.5, except random's (see Anomalies). By worker model, JEPA is clearly above chance only on `deepseek-reasoner` (0.713 [0.630, 0.789]), the model with most of the timeouts; the other three intervals include 0.5. The flag is a post hoc check. The exclusion analysis and the per-worker analysis are pre-specified.

## What was run

- **Embeddings:** `all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 91.6 MB download, 256 word pieces, unit length. 17,588 steps, 15,313 distinct texts. 14.2% of distinct texts and 19.8% of steps inside the first four are truncated. The cache is keyed by content hash and holds development rooms only.
- **Folds:** 5 folds of 17 rooms, linked rooms together. In each fold about 15% of the training rooms are set aside for early stopping, so the scored fold never affects training.
- **Models:** trained on whole successful runs (388 to 505 per fold); scored on the first k steps only. Fixed settings: batch 64, AdamW with weight decay 1e-4, patience 10, predictor hidden width 128.
- **Search:** 12 configurations each for JEPA and the comparator, seed 0, 5 folds. Then 5 seeds of both selected configurations, both controls and one diagnostic, each on 5 folds plus one fit on training rooms scored on validation rooms.
- **Comparator selection:** the best configuration at our k, so that the comparison is at the same prefix.

**Timing.** The first timed configuration took 10 s per fold for JEPA and 20 s for the comparator, which projects to about 30 minutes of search and 30 minutes of final runs. Actual: embedding 89 s, search 1,418 s, final runs 1,468 s, analysis 12 s; about 50 minutes in all, on a CPU shared with other jobs. No epochs were cut.

## Selection

- JEPA selection is optimistic: the best of 36 values (12 configurations by 3 prefixes) scored 0.628 with seed 0. If configuration and k are chosen on four folds and scored on the fifth, the estimate is 0.596 for JEPA and 0.654 for the comparator.
- JEPA depends strongly on the configuration: 0.510 to 0.628 at k = 3 and 0.427 to 0.598 at k = 4. The comparator ranges from 0.632 to 0.701 at k = 3. All 12 comparator configurations score above the best JEPA configuration at k = 3.
- Trained on training rooms and scored on validation rooms (46 pairs, too few to separate methods): JEPA 0.643, comparator 0.670.

## Scrambled order

At k = 3 the scrambled prefix scores higher than the intact one in 97.8% of runs (mean shift +0.115 [0.112, 0.118]). The check behaves as expected, but it is weak evidence: the comparator (94.3%) and the control with a frozen random predictor (98.4%) pass it too.

## Collapse

No run was void. The lowest mean embedding standard deviation at any epoch was 0.60 across the JEPA search and 0.70 across the selected runs (threshold 0.05). The selected JEPA has a participation ratio of 21.3 out of 64.

## Anomalies and suspected problems

1. **Random baseline at 0.460, interval [0.427, 0.492].** Not a bug as far as we can tell: 2,000 other draws average 0.499 with SD 0.037 per seed, so a five-seed mean of 0.460 is about 2.4 standard errors low. The bootstrap treats the scores as given and does not cover this. The seeds were not changed. One consequence is that "JEPA minus random" is inflated by about 0.04.
2. **Timeout text is a model input.** It is in `content` by the converter's rule. It is a real event a monitor would see, not a label, but it makes the primary analysis partly a timeout detector. The test split should be read together with sensitivity analysis (a).
3. **Early stopping on raw prediction loss stops JEPA early** (median epoch 5), because the loss rises as the embedding spreads over more dimensions. A diagnostic that stops on loss divided by target variance gives 0.629 at k = 3, against 0.615 (paired difference not distinguishable from zero), and still trails the comparator. It was not used for selection.
4. **Runs with one step.** Four failed runs ended at step 1 after a timeout, and one of them is in a mixed task. They have no transition. They get the mean score of the fold's successful training runs, so that every run has a number, as `scripts/aggregate.py` requires. During the search they counted as ties; the effect is at most a pair or two and no selection changes.
5. **k = 4 exposes missing tool calls.** Runs of a pair share agents and action types in 99.2% of pairs at k = 2 and 3 but 81.3% at k = 4, because a required tool call at step 4 was made in one run and not in the other. This is behaviour, not an inserted label.
6. **"Fewer steps" over whole runs** scores 0.793 on development data. Context only; it is constant at a fixed k.
7. The development rooms are mostly gsm-hard (90 of 123 mixed tasks), while the test split is mostly livecodebench. JEPA scores 0.572 on gsm-hard and 0.733 on livecodebench (66 pairs).

## Deviations and choices the brief left open

- The brief names `literature/topics/t7_trace_monitoring.md`; the file is `t7_traces.md`.
- The comparator has no target encoder and no regulariser, so its 12 configurations are drawn from the 24 that differ in width, depth, dropout and learning rate.
- Pooled AUROC is computed within each fold and averaged, because folds use different models.
- The supervised probe first ran on text vectors scaled for the networks, and every fold chose the smallest C. It now uses unit-length vectors. This was changed after the first analysis; it concerns only the reference.
- Added: the normalised-stop diagnostic, the timeout-flag check, exclusion of runs timed out inside the prefix, and the training-to-validation fit. None affects selection.
- Text length is oriented "longer means failure" throughout. Without timed-out runs it falls below 0.5 (0.442), so its direction is not stable.
- Manager's additions: room-level intervals are beside the task-level ones; per-run rows are in `runs/dev_monitor/results_scores.jsonl` (selected k only; `results_scores_rehearsal.jsonl` for the validation-room fit). Dataset, split file, step fields and vocabularies are configuration.
- The within-task AUROC is our own implementation, because paired differences and seed averages need its per-task table. A test checks that it agrees with `stats.within_task_auroc`.
- Embedding statistics are logged for every epoch in `runs/dev_monitor/train_log.jsonl`.

## For the freeze

`configs/monitor/selected/` holds one file per method, all at k = 3. `load_runs` has the guarded confirmatory path; the runner has no confirmatory stage yet, and test-room embeddings do not exist.

## Tables

`jepa_normalised_stop` is the diagnostic of anomaly 3. `supervised_probe` is a reference that uses outcomes. Tied pairs are given for methods without seeds. `claude-opus-4-8` ran once per task and has no pairs.

### Development table

| Method | k | Within-task AUROC | 95% over tasks | 95% over rooms | SD over seeds | Tied pairs | Pooled AUROC (secondary) |
|---|---|---|---|---|---|---|---|
| jepa | 2 | 0.559 | [0.518, 0.598] | [0.515, 0.602] | 0.025 |  | 0.533 |
| jepa | 3 | 0.615 | [0.559, 0.668] | [0.557, 0.667] | 0.017 |  | 0.590 |
| jepa | 4 | 0.523 | [0.469, 0.576] | [0.461, 0.583] | 0.029 |  | 0.439 |
| next_embedding | 2 | 0.614 | [0.548, 0.677] | [0.551, 0.667] | 0.020 |  | 0.506 |
| next_embedding | 3 | 0.673 | [0.606, 0.736] | [0.602, 0.733] | 0.028 |  | 0.586 |
| next_embedding | 4 | 0.663 | [0.596, 0.726] | [0.597, 0.730] | 0.009 |  | 0.565 |
| random | 2 | 0.460 | [0.427, 0.492] | [0.430, 0.492] | 0.046 |  | 0.494 |
| random | 3 | 0.460 | [0.427, 0.492] | [0.430, 0.492] | 0.046 |  | 0.494 |
| random | 4 | 0.460 | [0.427, 0.492] | [0.430, 0.492] | 0.046 |  | 0.494 |
| markov | 2 | 0.504 | [0.500, 0.512] | [0.500, 0.514] |  | 244 | 0.398 |
| markov | 3 | 0.496 | [0.488, 0.500] | [0.486, 0.500] |  | 244 | 0.602 |
| markov | 4 | 0.504 | [0.500, 0.512] | [0.500, 0.514] |  | 244 | 0.398 |
| mahalanobis | 2 | 0.476 | [0.404, 0.549] | [0.411, 0.538] |  | 2 | 0.454 |
| mahalanobis | 3 | 0.502 | [0.431, 0.575] | [0.423, 0.580] |  | 1 | 0.525 |
| mahalanobis | 4 | 0.593 | [0.520, 0.671] | [0.527, 0.659] |  | 0 | 0.543 |
| text_length | 2 | 0.541 | [0.465, 0.610] | [0.460, 0.627] |  | 2 | 0.440 |
| text_length | 3 | 0.547 | [0.476, 0.614] | [0.475, 0.624] |  | 1 | 0.476 |
| text_length | 4 | 0.577 | [0.504, 0.642] | [0.493, 0.665] |  | 0 | 0.484 |
| jepa_frozen_predictor | 2 | 0.511 | [0.470, 0.553] | [0.475, 0.546] | 0.044 |  | 0.562 |
| jepa_frozen_predictor | 3 | 0.556 | [0.508, 0.606] | [0.506, 0.602] | 0.028 |  | 0.563 |
| jepa_frozen_predictor | 4 | 0.563 | [0.512, 0.617] | [0.509, 0.618] | 0.025 |  | 0.547 |
| jepa_shuffled_target | 2 | 0.480 | [0.443, 0.518] | [0.443, 0.519] | 0.045 |  | 0.401 |
| jepa_shuffled_target | 3 | 0.519 | [0.477, 0.561] | [0.478, 0.558] | 0.028 |  | 0.580 |
| jepa_shuffled_target | 4 | 0.454 | [0.408, 0.505] | [0.394, 0.516] | 0.030 |  | 0.419 |
| jepa_normalised_stop | 2 | 0.570 | [0.525, 0.613] | [0.528, 0.612] | 0.025 |  | 0.553 |
| jepa_normalised_stop | 3 | 0.629 | [0.574, 0.683] | [0.566, 0.690] | 0.031 |  | 0.597 |
| jepa_normalised_stop | 4 | 0.572 | [0.524, 0.622] | [0.517, 0.626] | 0.043 |  | 0.446 |
| supervised_probe | 2 | 0.577 | [0.502, 0.650] | [0.498, 0.650] |  | 2 | 0.698 |
| supervised_probe | 3 | 0.604 | [0.528, 0.677] | [0.540, 0.667] |  | 1 | 0.699 |
| supervised_probe | 4 | 0.634 | [0.557, 0.703] | [0.567, 0.700] |  | 0 | 0.712 |

### JEPA minus each other method, paired

| Method | k | Difference | 95% over tasks | 95% over rooms |
|---|---|---|---|---|
| next_embedding | 2 | -0.054 | [-0.111, 0.009] | [-0.112, 0.010] |
| next_embedding | 3 | -0.058 | [-0.106, -0.007] | [-0.103, -0.011] |
| next_embedding | 4 | -0.140 | [-0.201, -0.076] | [-0.207, -0.069] |
| random | 2 | +0.099 | [0.044, 0.155] | [0.045, 0.151] |
| random | 3 | +0.155 | [0.088, 0.220] | [0.084, 0.221] |
| random | 4 | +0.063 | [-0.003, 0.130] | [-0.016, 0.138] |
| markov | 2 | +0.055 | [0.013, 0.095] | [0.012, 0.098] |
| markov | 3 | +0.119 | [0.063, 0.172] | [0.061, 0.173] |
| markov | 4 | +0.019 | [-0.035, 0.072] | [-0.042, 0.078] |
| mahalanobis | 2 | +0.084 | [0.006, 0.162] | [0.010, 0.167] |
| mahalanobis | 3 | +0.113 | [0.024, 0.195] | [0.026, 0.197] |
| mahalanobis | 4 | -0.071 | [-0.154, 0.011] | [-0.156, 0.012] |
| text_length | 2 | +0.019 | [-0.057, 0.097] | [-0.076, 0.108] |
| text_length | 3 | +0.068 | [-0.012, 0.153] | [-0.025, 0.150] |
| text_length | 4 | -0.054 | [-0.135, 0.032] | [-0.153, 0.034] |
| jepa_frozen_predictor | 2 | +0.049 | [0.002, 0.093] | [0.001, 0.096] |
| jepa_frozen_predictor | 3 | +0.059 | [0.015, 0.101] | [0.013, 0.105] |
| jepa_frozen_predictor | 4 | -0.040 | [-0.102, 0.023] | [-0.103, 0.026] |
| jepa_shuffled_target | 2 | +0.080 | [0.031, 0.132] | [0.023, 0.139] |
| jepa_shuffled_target | 3 | +0.096 | [0.049, 0.145] | [0.039, 0.151] |
| jepa_shuffled_target | 4 | +0.068 | [0.024, 0.111] | [0.023, 0.119] |
| jepa_normalised_stop | 2 | -0.011 | [-0.037, 0.016] | [-0.036, 0.017] |
| jepa_normalised_stop | 3 | -0.014 | [-0.036, 0.007] | [-0.041, 0.009] |
| jepa_normalised_stop | 4 | -0.050 | [-0.086, -0.011] | [-0.090, -0.012] |
| supervised_probe | 2 | -0.018 | [-0.094, 0.059] | [-0.087, 0.058] |
| supervised_probe | 3 | +0.011 | [-0.060, 0.084] | [-0.052, 0.072] |
| supervised_probe | 4 | -0.111 | [-0.198, -0.022] | [-0.201, -0.023] |

### Search, seed 0

| Method | # | Width | Depth | Dropout | LR | EMA | Weights | AUROC k=2 | AUROC k=3 | AUROC k=4 | Held-out error / target variance | Mean epoch kept | Embedding SD | Lowest SD, any epoch | Participation ratio | Void | Seconds | Config hash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jepa | 0 | 128 | 4 | 0.1 | 0.0003 | 0.996 | [25, 25, 1] | 0.504 | 0.535 | 0.492 | 0.54 | 9 | 0.98 | 0.68 | 40.2 | no | 161 | `982563f0b08e5ec6` |
| jepa | 1 | 32 | 2 | 0.1 | 0.001 | 0.996 | [1, 1, 0.04] | 0.488 | 0.596 | 0.598 | 0.28 | 6 | 1.02 | 0.85 | 13.3 | no | 28 | `f6ad86d6b01a0d42` |
| jepa | 2 | 32 | 2 | 0.1 | 0.0003 | 0.99 | [25, 25, 1] | 0.435 | 0.555 | 0.541 | 0.42 | 8 | 0.99 | 0.74 | 10.8 | no | 36 | `a44d58ca3150db9d` |
| jepa | 3 | 128 | 2 | 0.1 | 0.0003 | 0.996 | [25, 25, 1] | 0.504 | 0.547 | 0.488 | 0.47 | 10 | 0.97 | 0.60 | 36.6 | no | 104 | `bc47bc719b7f6d52` |
| jepa | 4 | 64 | 2 | 0.1 | 0.001 | 0.996 | [1, 1, 0.04] | 0.541 | 0.628 | 0.484 | 0.44 | 4 | 1.00 | 0.77 | 20.9 | no | 39 | `29a217602da50d96` |
| jepa | 5 | 32 | 4 | 0.1 | 0.001 | 0.99 | [25, 25, 1] | 0.415 | 0.522 | 0.545 | 0.41 | 3 | 0.99 | 0.86 | 10.2 | no | 45 | `57fb5f1378009f4a` |
| jepa | 6 | 64 | 2 | 0.0 | 0.0003 | 0.996 | [1, 1, 0.04] | 0.520 | 0.579 | 0.476 | 0.50 | 9 | 1.00 | 0.67 | 21.8 | no | 37 | `e7843f6a034c1bf7` |
| jepa | 7 | 64 | 4 | 0.0 | 0.001 | 0.99 | [25, 25, 1] | 0.528 | 0.563 | 0.520 | 0.64 | 2 | 0.99 | 0.84 | 16.9 | no | 27 | `8bb69266373c58c0` |
| jepa | 8 | 64 | 2 | 0.0 | 0.0003 | 0.99 | [25, 25, 1] | 0.533 | 0.575 | 0.504 | 0.58 | 7 | 0.99 | 0.67 | 18.2 | no | 14 | `1d38b3f2ddff1c47` |
| jepa | 9 | 32 | 2 | 0.1 | 0.001 | 0.99 | [25, 25, 1] | 0.439 | 0.575 | 0.545 | 0.35 | 3 | 0.99 | 0.85 | 10.2 | no | 13 | `3ae27e8a374591bd` |
| jepa | 10 | 128 | 4 | 0.0 | 0.001 | 0.99 | [25, 25, 1] | 0.488 | 0.510 | 0.427 | 0.61 | 2 | 0.94 | 0.70 | 21.5 | no | 47 | `fc3cfc86820f8492` |
| jepa | 11 | 32 | 4 | 0.1 | 0.001 | 0.996 | [25, 25, 1] | 0.415 | 0.563 | 0.565 | 0.31 | 6 | 1.02 | 0.86 | 12.8 | no | 23 | `995d4b2d8efac666` |
| next_embedding | 0 | 128 | 4 | 0.1 | 0.0003 |  |  | 0.618 | 0.661 | 0.650 | 0.48 | 36 | 0.89 | 0.28 | 9.8 | no | 102 | `70c4e8f1ff747038` |
| next_embedding | 1 | 32 | 2 | 0.1 | 0.001 |  |  | 0.598 | 0.644 | 0.675 | 0.47 | 26 | 0.94 | 0.46 | 7.5 | no | 20 | `6df05bcc2ea24668` |
| next_embedding | 2 | 32 | 2 | 0.1 | 0.0003 |  |  | 0.598 | 0.632 | 0.663 | 0.48 | 69 | 0.96 | 0.48 | 7.7 | no | 93 | `17b2f73113303fbc` |
| next_embedding | 3 | 128 | 2 | 0.1 | 0.0003 |  |  | 0.573 | 0.661 | 0.654 | 0.48 | 40 | 0.88 | 0.36 | 10.4 | no | 115 | `b7313345c5914839` |
| next_embedding | 4 | 64 | 2 | 0.1 | 0.001 |  |  | 0.610 | 0.673 | 0.667 | 0.47 | 26 | 0.88 | 0.34 | 8.8 | no | 54 | `603d0a510ba0b0bd` |
| next_embedding | 5 | 128 | 4 | 0.1 | 0.001 |  |  | 0.598 | 0.652 | 0.671 | 0.47 | 21 | 0.87 | 0.23 | 10.9 | no | 100 | `552b8c31cdd37c59` |
| next_embedding | 6 | 32 | 4 | 0.1 | 0.001 |  |  | 0.602 | 0.636 | 0.675 | 0.47 | 26 | 0.93 | 0.36 | 7.2 | no | 48 | `9747ce74681f2c80` |
| next_embedding | 7 | 64 | 2 | 0.0 | 0.0003 |  |  | 0.610 | 0.681 | 0.691 | 0.48 | 43 | 0.91 | 0.38 | 8.0 | no | 72 | `ec3871ae38b38edf` |
| next_embedding | 8 | 64 | 4 | 0.0 | 0.001 |  |  | 0.614 | 0.685 | 0.699 | 0.48 | 19 | 0.87 | 0.27 | 7.4 | no | 46 | `a50ffd2333f7d8c4` |
| next_embedding | 9 | 32 | 4 | 0.0 | 0.0003 |  |  | 0.606 | 0.661 | 0.663 | 0.49 | 48 | 0.95 | 0.39 | 6.9 | no | 70 | `22be165079c1d12f` |
| next_embedding | 10 | 32 | 2 | 0.0 | 0.001 |  |  | 0.585 | 0.657 | 0.683 | 0.48 | 25 | 0.96 | 0.46 | 7.6 | no | 24 | `60fd5e7b4a03c053` |
| next_embedding | 11 | 64 | 2 | 0.1 | 0.0003 |  |  | 0.626 | 0.701 | 0.671 | 0.48 | 52 | 0.91 | 0.38 | 8.3 | no | 96 | `b6b3cc9a36a9751a` |

### Scrambled order

| Method | k | Scrambled minus intact | 95% over tasks | 95% over rooms | Share of runs higher | Successful | Failed | Mean intact | Mean scrambled |
|---|---|---|---|---|---|---|---|---|---|
| jepa | 2 | +0.163 | [0.154, 0.172] | [0.139, 0.190] | 0.878 | 0.871 | 0.881 | 0.162 | 0.325 |
| jepa | 3 | +0.115 | [0.112, 0.118] | [0.106, 0.126] | 0.978 | 0.983 | 0.976 | 0.143 | 0.258 |
| jepa | 4 | +0.098 | [0.095, 0.100] | [0.091, 0.105] | 0.931 | 0.915 | 0.937 | 0.187 | 0.285 |
| next_embedding | 2 | +0.477 | [0.453, 0.500] | [0.406, 0.546] | 0.883 | 0.951 | 0.852 | 0.571 | 1.048 |
| next_embedding | 3 | +0.301 | [0.292, 0.310] | [0.277, 0.325] | 0.943 | 0.977 | 0.928 | 0.449 | 0.750 |
| next_embedding | 4 | +0.282 | [0.276, 0.290] | [0.267, 0.297] | 0.967 | 0.992 | 0.956 | 0.393 | 0.676 |
| jepa_frozen_predictor | 2 | +0.093 | [0.090, 0.095] | [0.086, 0.100] | 0.951 | 0.961 | 0.947 | 0.845 | 0.937 |
| jepa_frozen_predictor | 3 | +0.110 | [0.109, 0.111] | [0.107, 0.112] | 0.984 | 0.991 | 0.981 | 0.841 | 0.951 |
| jepa_frozen_predictor | 4 | +0.113 | [0.111, 0.114] | [0.110, 0.115] | 0.988 | 0.988 | 0.988 | 0.844 | 0.957 |
| jepa_shuffled_target | 2 | -0.063 | [-0.081, -0.045] | [-0.117, -0.005] | 0.269 | 0.110 | 0.339 | 0.508 | 0.445 |
| jepa_shuffled_target | 3 | +0.009 | [0.004, 0.013] | [-0.003, 0.021] | 0.573 | 0.500 | 0.605 | 0.420 | 0.429 |
| jepa_shuffled_target | 4 | +0.004 | [0.000, 0.008] | [-0.006, 0.016] | 0.572 | 0.487 | 0.610 | 0.467 | 0.472 |
| jepa_normalised_stop | 2 | +0.167 | [0.163, 0.172] | [0.156, 0.179] | 0.921 | 0.935 | 0.915 | 0.206 | 0.374 |
| jepa_normalised_stop | 3 | +0.128 | [0.126, 0.131] | [0.122, 0.135] | 0.977 | 0.983 | 0.974 | 0.186 | 0.315 |
| jepa_normalised_stop | 4 | +0.116 | [0.113, 0.118] | [0.110, 0.121] | 0.944 | 0.937 | 0.948 | 0.233 | 0.349 |

### Sensitivity, k=3: all (2210 runs, 1539 failed; 123 mixed tasks, 246 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.615 | [0.559, 0.668] | [0.557, 0.667] |
| next_embedding | 0.673 | [0.606, 0.736] | [0.602, 0.733] |
| random | 0.460 | [0.427, 0.492] | [0.430, 0.492] |
| markov | 0.496 | [0.488, 0.500] | [0.486, 0.500] |
| mahalanobis | 0.502 | [0.431, 0.575] | [0.423, 0.580] |
| text_length | 0.547 | [0.476, 0.614] | [0.475, 0.624] |
| jepa_frozen_predictor | 0.556 | [0.508, 0.606] | [0.506, 0.602] |
| jepa_shuffled_target | 0.519 | [0.477, 0.561] | [0.478, 0.558] |
| jepa_normalised_stop | 0.629 | [0.574, 0.683] | [0.566, 0.690] |
| supervised_probe | 0.604 | [0.528, 0.677] | [0.540, 0.667] |

### Sensitivity, k=3: without timed-out runs (1879 runs, 1297 failed; 72 mixed tasks, 139 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.535 | [0.466, 0.601] | [0.458, 0.607] |
| next_embedding | 0.546 | [0.460, 0.631] | [0.459, 0.626] |
| random | 0.447 | [0.406, 0.488] | [0.404, 0.490] |
| markov | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| mahalanobis | 0.514 | [0.420, 0.606] | [0.428, 0.601] |
| text_length | 0.442 | [0.355, 0.531] | [0.355, 0.537] |
| jepa_frozen_predictor | 0.488 | [0.431, 0.544] | [0.433, 0.544] |
| jepa_shuffled_target | 0.499 | [0.447, 0.551] | [0.452, 0.545] |
| jepa_normalised_stop | 0.535 | [0.469, 0.603] | [0.455, 0.604] |
| supervised_probe | 0.478 | [0.380, 0.572] | [0.377, 0.578] |

### Sensitivity, k=3: without runs timed out inside the prefix (not pre-specified) (1957 runs, 1364 failed; 82 mixed tasks, 160 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.554 | [0.494, 0.616] | [0.478, 0.619] |
| next_embedding | 0.581 | [0.496, 0.661] | [0.488, 0.656] |
| random | 0.457 | [0.419, 0.494] | [0.422, 0.495] |
| markov | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| mahalanobis | 0.516 | [0.423, 0.604] | [0.424, 0.613] |
| text_length | 0.422 | [0.336, 0.506] | [0.342, 0.516] |
| jepa_frozen_predictor | 0.494 | [0.444, 0.547] | [0.439, 0.546] |
| jepa_shuffled_target | 0.517 | [0.466, 0.566] | [0.471, 0.567] |
| jepa_normalised_stop | 0.553 | [0.492, 0.614] | [0.476, 0.618] |
| supervised_probe | 0.503 | [0.415, 0.589] | [0.412, 0.587] |

### Sensitivity, k=3: domain gsm-hard (1820 runs, 1366 failed; 90 mixed tasks, 180 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.572 | [0.503, 0.635] | [0.504, 0.631] |
| next_embedding | 0.635 | [0.558, 0.710] | [0.545, 0.714] |
| random | 0.472 | [0.437, 0.508] | [0.433, 0.511] |
| markov | 0.494 | [0.483, 0.500] | [0.482, 0.500] |
| mahalanobis | 0.447 | [0.367, 0.528] | [0.363, 0.537] |
| text_length | 0.519 | [0.439, 0.606] | [0.434, 0.611] |
| jepa_frozen_predictor | 0.525 | [0.470, 0.581] | [0.473, 0.573] |
| jepa_shuffled_target | 0.519 | [0.471, 0.566] | [0.475, 0.565] |
| jepa_normalised_stop | 0.589 | [0.526, 0.653] | [0.519, 0.658] |
| supervised_probe | 0.592 | [0.508, 0.675] | [0.511, 0.663] |

### Sensitivity, k=3: domain livecodebench (390 runs, 173 failed; 33 mixed tasks, 66 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.733 | [0.642, 0.812] | [0.648, 0.809] |
| next_embedding | 0.776 | [0.667, 0.879] | [0.693, 0.858] |
| random | 0.427 | [0.361, 0.494] | [0.374, 0.479] |
| markov | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| mahalanobis | 0.652 | [0.515, 0.788] | [0.500, 0.797] |
| text_length | 0.621 | [0.485, 0.758] | [0.486, 0.766] |
| jepa_frozen_predictor | 0.639 | [0.548, 0.727] | [0.550, 0.711] |
| jepa_shuffled_target | 0.518 | [0.442, 0.588] | [0.444, 0.600] |
| jepa_normalised_stop | 0.736 | [0.636, 0.824] | [0.629, 0.830] |
| supervised_probe | 0.636 | [0.485, 0.773] | [0.512, 0.786] |

### Sensitivity, k=3: worker claude-opus-4-8 (170 runs, 89 failed; 0 mixed tasks, 0 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | nan | [nan, nan] | [nan, nan] |
| next_embedding | nan | [nan, nan] | [nan, nan] |
| random | nan | [nan, nan] | [nan, nan] |
| markov | nan | [nan, nan] | [nan, nan] |
| mahalanobis | nan | [nan, nan] | [nan, nan] |
| text_length | nan | [nan, nan] | [nan, nan] |
| jepa_frozen_predictor | nan | [nan, nan] | [nan, nan] |
| jepa_shuffled_target | nan | [nan, nan] | [nan, nan] |
| jepa_normalised_stop | nan | [nan, nan] | [nan, nan] |
| supervised_probe | nan | [nan, nan] | [nan, nan] |

### Sensitivity, k=3: worker claude-sonnet-4-6 (510 runs, 333 failed; 39 mixed tasks, 78 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.518 | [0.420, 0.615] | [0.413, 0.618] |
| next_embedding | 0.495 | [0.364, 0.623] | [0.374, 0.618] |
| random | 0.423 | [0.369, 0.474] | [0.369, 0.477] |
| markov | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| mahalanobis | 0.526 | [0.385, 0.654] | [0.393, 0.662] |
| text_length | 0.423 | [0.295, 0.551] | [0.298, 0.564] |
| jepa_frozen_predictor | 0.485 | [0.400, 0.572] | [0.400, 0.572] |
| jepa_shuffled_target | 0.531 | [0.454, 0.603] | [0.460, 0.603] |
| jepa_normalised_stop | 0.549 | [0.451, 0.636] | [0.456, 0.638] |
| supervised_probe | 0.462 | [0.333, 0.603] | [0.330, 0.600] |

### Sensitivity, k=3: worker deepseek-reasoner (510 runs, 319 failed; 53 mixed tasks, 106 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.713 | [0.630, 0.789] | [0.629, 0.790] |
| next_embedding | 0.823 | [0.749, 0.891] | [0.733, 0.898] |
| random | 0.485 | [0.436, 0.536] | [0.432, 0.536] |
| markov | 0.491 | [0.472, 0.500] | [0.469, 0.500] |
| mahalanobis | 0.443 | [0.330, 0.557] | [0.321, 0.571] |
| text_length | 0.698 | [0.594, 0.802] | [0.593, 0.795] |
| jepa_frozen_predictor | 0.645 | [0.574, 0.717] | [0.569, 0.718] |
| jepa_shuffled_target | 0.543 | [0.481, 0.608] | [0.481, 0.610] |
| jepa_normalised_stop | 0.740 | [0.660, 0.821] | [0.653, 0.817] |
| supervised_probe | 0.717 | [0.604, 0.821] | [0.608, 0.817] |

### Sensitivity, k=3: worker gpt-4.1 (510 runs, 414 failed; 21 mixed tasks, 42 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.595 | [0.486, 0.700] | [0.482, 0.700] |
| next_embedding | 0.695 | [0.552, 0.824] | [0.550, 0.833] |
| random | 0.490 | [0.414, 0.571] | [0.418, 0.579] |
| markov | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| mahalanobis | 0.595 | [0.452, 0.715] | [0.475, 0.725] |
| text_length | 0.476 | [0.310, 0.643] | [0.333, 0.643] |
| jepa_frozen_predictor | 0.481 | [0.381, 0.576] | [0.384, 0.580] |
| jepa_shuffled_target | 0.471 | [0.386, 0.552] | [0.387, 0.561] |
| jepa_normalised_stop | 0.562 | [0.433, 0.686] | [0.426, 0.691] |
| supervised_probe | 0.667 | [0.524, 0.810] | [0.500, 0.795] |

### Sensitivity, k=3: worker gpt-5.4 (510 runs, 384 failed; 10 mixed tasks, 20 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.515 | [0.345, 0.690] | [0.345, 0.690] |
| next_embedding | 0.525 | [0.275, 0.765] | [0.275, 0.765] |
| random | 0.410 | [0.310, 0.490] | [0.310, 0.490] |
| markov | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| mahalanobis | 0.525 | [0.249, 0.800] | [0.249, 0.800] |
| text_length | 0.375 | [0.150, 0.575] | [0.150, 0.575] |
| jepa_frozen_predictor | 0.515 | [0.390, 0.635] | [0.390, 0.635] |
| jepa_shuffled_target | 0.445 | [0.300, 0.575] | [0.300, 0.575] |
| jepa_normalised_stop | 0.495 | [0.345, 0.660] | [0.345, 0.660] |
| supervised_probe | 0.425 | [0.175, 0.675] | [0.175, 0.675] |

### Fitted on training rooms, scored on validation rooms, k=3 (23 mixed tasks, 46 pairs)

| Method | Within-task AUROC | 95% over tasks | 95% over rooms |
|---|---|---|---|
| jepa | 0.643 | [0.535, 0.743] | [0.500, 0.736] |
| next_embedding | 0.670 | [0.526, 0.813] | [0.506, 0.840] |
| random | 0.457 | [0.391, 0.522] | [0.406, 0.533] |
| markov | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| mahalanobis | 0.630 | [0.457, 0.804] | [0.500, 0.696] |
| text_length | 0.478 | [0.326, 0.630] | [0.348, 0.714] |
| jepa_frozen_predictor | 0.530 | [0.443, 0.617] | [0.438, 0.641] |
| jepa_shuffled_target | 0.548 | [0.443, 0.639] | [0.465, 0.648] |
| jepa_normalised_stop | 0.609 | [0.491, 0.722] | [0.472, 0.711] |
| supervised_probe | 0.522 | [0.348, 0.696] | [0.353, 0.625] |

### Training diagnostics, 5 seeds by 5 folds

| Method | Void seeds | Embedding SD | Lowest SD, any epoch | Participation ratio | Held-out error / target variance | Epoch kept: median (range) |
|---|---|---|---|---|---|---|
| jepa | 0 | 1.00 | 0.70 | 21.3 | 0.37 | 5 (3 to 7) |
| next_embedding | 0 | 0.91 | 0.31 | 8.7 | 0.48 | 54 (36 to 64) |
| jepa_frozen_predictor | 0 | 0.96 | 0.69 | 19.7 | 1.77 | 7 (4 to 11) |
| jepa_shuffled_target | 0 | 0.97 | 0.70 | 15.8 | 1.12 | 2 (1 to 3) |
| jepa_normalised_stop | 0 | 1.02 | 0.70 | 29.4 | 0.34 | 9 (5 to 19) |
