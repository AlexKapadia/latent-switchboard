# Notes on the statistics code

Code: `src/eventjepa/stats.py` (functions) and `scripts/aggregate.py` (verdicts). Written on 2026-12-27, before any confirmatory result existed. Rules: `PREREGISTRATION.md`, section 9.

    uv run python scripts/aggregate.py                                   # results/
    uv run python scripts/aggregate.py FOLDER --ceiling FILE --frozen FILE

The script writes `summary.md` into the folder. Outside `results/` it is stamped "DEVELOPMENT DATA, NOT A RESULT".

## Input files

All files sit directly in the folder. Subfolders are not read.

| File | Content |
|---|---|
| `results*.jsonl` | Result rows |
| `runs*.jsonl` | Testbed run records (`testbed/TRACE_SCHEMA.md`) of the H1 comparison, unchanged |
| `ceiling_runs.jsonl` | Run records of the ceiling check: a copy of that phase's `runs.jsonl`, or give its path with `--ceiling` |
| `frozen.json` | Values fixed in section 12 |
| `exclusions.jsonl` | One record per task lost twice to infrastructure: `task_id`, `reason`. The task is dropped from H1 for both routers |

### Result row

The existing fields stay: `config_hash`, `git_commit`, `seed`, `dataset`, `method`, `setting`, `metric`, `value`, `collapsed`. These are added:

| Field | Needed for | Meaning |
|---|---|---|
| `hypothesis` | all | `H2`, `H3`, `H4` or `H5`. Rows without it are ignored and counted |
| `split` | all | `test` for confirmatory rows. In `results/`, other rows are ignored and counted |
| `unit` | H2, H5 | H2: `task_id`. H5: `run_id`, or a step identifier for misrouted steps |
| `cluster` | H2, H5 | H2: template (`task_group`). H5: `task_id` |
| `weight` | H2 | Number of scored decisions of the task |
| `outcome` | H5 | `true` if the run failed (or the step was misrouted), otherwise `false` |

`setting` is a list of `key=value` pairs separated by commas. Its keys must be exactly those below; rows with other keys (for example `prefix=`) are not used.

| Hypothesis | `dataset` | `method` | `setting` | `metric` | Rows |
|---|---|---|---|---|---|
| H2 | any | `jepa`, `logreg`, `gbt`, `supervised_transformer`, `masked_pretrain` | `train=all`, `train=8` | `routing_accuracy_after_first` | one per seed and task: share of acceptable choices after the first decision |
| H2, beside | any | `jepa_random_predictor`, `jepa_shuffled_target`, `jepa_copy_state` | same | same | same |
| H2, beside | any | the five methods of row 1 | `train=4`, `train=16` | same | same |
| H2, beside | any | `jepa`, `llm_supervisor` | `train=all,eval=live` | same | same |
| H3 | `bpic2012`, `bpic2017` | `jepa_probe`, `supervised_scratch` | `labels=0.01,task=accepted` and so on | `weighted_prefix_auc` | one per seed 0 to 4 and outcome task (three per log) |
| H3, secondary | same | same | `labels=0.01,task=accepted,draw=0` | same | `seed` is the pretraining seed; ten draws |
| H4 | `bpic2017` | `jepa_probe` (pretrained on BPI 2012), `supervised_scratch` (same inputs) | as H3 | same | as H3 |
| H5 | `maadbench` | `jepa`, `markov1_surprise`, `mahalanobis`, `text_length`, `random` | `k=4,order=intact` | `failure_score` | one per seed and run; higher means more likely to fail |
| H5 | `maadbench` | `jepa` | `k=4,order=scrambled` | same | same runs and seeds |
| H5 | `testbed` | `jepa` | `k=4,order=intact` | same | same |
| H5 | `testbed` | `jepa` | `order=intact` | `misroute_score` | one per seed and routed step |
| H5 | `aftraj` | `jepa` | `k=4,order=intact,origin=natural`, `...origin=injected` | `failure_score` | successful runs appear under both |
| H5, beside | `maadbench` | `next_step_embedding`, `supervised_probe` | `k=4,order=intact` | same | same |

- A method without randomness may use `seed: null` in H2 and H5. Every other method needs exactly the frozen seeds.
- A void run keeps its rows, with `collapsed: true`; `value` may then be null.
- H1 uses the router names `jepa` and `llm_supervisor` in the run records. `run_id` must be unique.

### `frozen.json`

| Key | Meaning |
|---|---|
| `ceiling_tasks` | Number of tasks in the ceiling check |
| `h1_time_margin` | M, as a fraction. Must equal half of the median routing share to three decimals |
| `h1_tasks`, `h1_repeats` | Planned test tasks; repeats per task and router |
| `h2_tasks`, `h2_seeds` | Test tasks with at least one decision after the first; seeds |
| `h5_k`, `h5_runs`, `h5_seeds` | Prefix length; number of scored MAADBench test runs; seeds |

A hypothesis gets "NO VERDICT", with the list of problems, when a row is missing, duplicated or without a value, when counts differ from `frozen.json`, or when two methods were not scored on the same units.

## Definitions

- **Intervals** are percentile bootstraps with 20,000 resamples. A two-sided 95% interval uses the 2.5th and 97.5th percentiles, a one-sided 95% bound the 5th or 95th.
- **Holm for intervals.** "Holm-corrected intervals excluding zero" is read as: Holm-adjusted two-sided bootstrap p-value under 0.05. p = 2 x min(share of resamples <= 0, share >= 0), with one added to each count and to the number of resamples, so p is never 0. Tables show adjusted p-values beside unadjusted intervals. H3 and H4 use the p-value of the paired t-test, which matches the t-interval.
- **Effect sizes.** d_z = mean(a - b) / sd(a - b), sd with n - 1. Rates: difference in percentage points.
- **Achievable margin** (section 12): `detectable_margin(diffs, clusters, n_clusters=35)`. Pilot per-task differences are centred at zero, clusters are drawn with replacement, and each simulated study gets the same one-sided bound as the real test. Use a pilot with the planned number of repeats. With `tasks_per_cluster=None` each drawn cluster keeps its pilot size. If that is smaller than in the test split, the margin comes out too large. `tasks_per_cluster` draws tasks inside a cluster to the planned size; a cluster with one pilot task then repeats that task, which overstates clustering. Report both.
- Values within 1e-12 of a threshold count as equal to it.

## Ambiguities in the pre-registration and the reading implemented

**Ceiling check**
1. "Under 5%" does not say mean or median. H1's time criterion is unreachable if either is under 5%.
2. "Median routing share" is taken over tasks, repeats averaged first (section 5.1 says "per task"). `testbed/analysis.py` takes it over runs and uses 2,000 or 10,000 resamples, so its figures can differ slightly. M must come from this script.

**H1**

3. Section 9 asks for Holm over H1's two tests, but also states each criterion as a plain one-sided 95% bound. Both are required. Because H1 already needs both parts, Holm is not needed to control error; it makes the test stricter. If only Holm fails, the verdict is "inconclusive" and the note says so.
4. The combination of outcomes is not spelled out. Used here: supported if success is non-inferior and time is met; not supported if success is inferior or time is not met; otherwise inconclusive.

**H2**

5. Accuracy is the share of decisions, so tasks are weighted by their number of decisions. Seeds are averaged within task; the interval does not include seed variation.
6. The verdict uses offline rows only. Live accuracy is shown beside it, because no rule says what a disagreement does. Offline rows should be the learned router alone, without fallback to the LLM, or the inputs are no longer identical.

**H3 and H4**

7. The general sentence in section 9 names a bootstrap over seeds, while the power statement (1.24 standard deviations) is a t-interval. The t-interval decides, because it is wider. The bootstrap is shown.
8. Holm (four tests in H3, two in H4) is applied on top of "interval excludes zero". This is stricter than the stated power calculation assumes. The report always says what the verdict would be without it.
9. A void seed leaves four pairs. That cell does not pass, and its p-value is set to 1 so that the family keeps its size. The same holds for H2 cells and for H5's primary test.

**H5**

10. "Interval excluding 0.5" means above 0.5.
11. "Exceeds the best trivial baseline's" could be a comparison of estimates against one baseline. Implemented: the paired 95% interval of the difference must be above zero against each of the four baselines at the same prefix. This needs no choice of "best" on test data.
12. The baselines are those of section 12.1. "Steps so far" is constant at fixed k; agent identity is covered by the Markov score.
13. "The scrambled-order control behaves as expected": the mean paired difference, scrambled minus intact, has an interval above zero, over all scored runs.
14. "Disagree" is not defined. A secondary analysis disagrees if its AUROC estimate is not above 0.5, or if one of its seeds is void. Any one of the four (testbed failures, misrouted steps, AFTraj natural, AFTraj injected) downgrades to "partly supported". Their rows are required.
15. Several seeds: the AUROC is computed per seed and averaged. Scores are not averaged first, since that would test an ensemble.

**H0**

16. "Partly supported" H2 does not count as support, so H0 is retained.

## What cannot be computed as written

- **Bootstrap over test cases (H3, secondary)** needs per-case predictions, which result rows do not hold.
- **AFTraj, natural failures:** only 7 tasks have both a success and a natural failure (69 pairs; counted from the converted runs). The estimate will be very noisy, and by reading 14 it can still downgrade H5.
- **MAADBench clustering.** The rule resamples tasks. Tasks of one room share puzzles, and 85 livecodebench rooms are linked, so these intervals are probably too narrow. A bootstrap over rooms would be a useful sensitivity analysis. It is not pre-registered and not implemented.
- **Label draws (H3, secondary)** are resampled within each seed, as if every seed had its own draws. If the same ten subsets are reused for all seeds, the interval misses part of the variation.
