# Brief for the statistics engineer (Stage 9: analysis code written before any confirmatory result exists)

You work alone and share no context with anyone. The manager will rerun your tests and read your code. The point of doing this now is that the analysis is fixed in code before any test-split result exists. Implement the pre-registered rules exactly. Where the pre-registration is ambiguous, choose the more conservative reading, implement it, and list it in your report; do not resolve an ambiguity silently.

## Read first

- `PREREGISTRATION.md`, all of it, above all sections 5.1, 7, 8, 9, 11, 12 and 12.1 and the Deviations list. Section 9 holds the decision rules.
- `testbed/analysis.py` (the testbed engineer's bootstrap over templates; another engineer owns it, **do not edit it**), `src/eventjepa/metrics.py`, `testbed/TRACE_SCHEMA.md`, and the result-row format written by `scripts/run_experiment.py`.
- `literature/topics/t8_eval_method.md` (answers on non-inferiority, clustering and power).
- `lean/STATEMENTS.md` for the identities that are formally proved (AUC invariance, speed-up bound).

## Where things are

Repository: `/Users/kapadia/dev/JEPA Multi Agent Orchestration ` (the folder name ends in a space; always quote the path). Python through `uv run`; numpy, scipy, pandas and scikit-learn are available. Other engineers share the environment: do not run `uv add` or `uv sync`. Use at most 2 CPU threads; other jobs are running.

## Files you own

`src/eventjepa/stats.py` (new), `scripts/aggregate.py` (new), `tests/test_stats.py`, `tests/test_aggregate.py`, `reports/stats_notes.md`. Touch nothing else. No git commands that change state. Never write to `results/` (your tests use temporary folders).

## What to build

### `src/eventjepa/stats.py` (pure functions, seeded, no file access)

1. `cluster_bootstrap(values, clusters, statistic, n=20000, seed)`: resamples clusters with replacement, keeps all rows of a cluster together, returns the point estimate and the resampled distribution. Vectorised enough that 20,000 resamples over 345 tasks in 35 clusters take seconds.
2. `paired_cluster_diff(a, b, units, clusters, ...)`: paired difference of means between two methods on the same units (tasks), repeats already averaged within unit, with percentile intervals: two-sided 95% and one-sided 95% lower and upper bounds.
3. `noninferiority(diff_distribution, margin)`: verdict "non-inferior" if the one-sided 95% lower bound is above −margin; "inferior" if the two-sided 95% upper bound is below −margin; otherwise "inconclusive". Exactly as section 9 words it.
4. `median_time_reduction(ours, reference, units, clusters, ...)`: R = 1 − median over tasks of our time / median over tasks of the reference time, repeats averaged within task, with the one-sided 95% lower bound by cluster bootstrap; and `time_criterion(lower_bound, M)`.
5. `paired_seed_interval(diffs)`: mean and 95% t-interval of paired differences across seeds (5 seeds gives the half-width of 1.24 standard deviations mentioned in section 9; check that number in a test), and a percentile bootstrap over seeds as a second opinion.
6. `two_level_bootstrap(values[pretrain_seed][label_draw], ...)`: resample pretraining seeds, then label draws within seed.
7. `holm(p_values)` and a Holm procedure for intervals: section 9 asks for "Holm-corrected intervals excluding zero". Implement this as Holm on two-sided bootstrap p-values (p = 2 × min(share of resamples ≤ 0, share ≥ 0), with the usual +1 correction so p is never 0), and report the adjusted p-values beside unadjusted intervals. State this reading in your notes.
8. `within_task_auroc(scores, outcomes, tasks)`: over pairs of runs of one task with different outcomes, the share in which the failed run has the higher score, ties one half; pooled over pairs and also averaged over tasks; bootstrap over tasks. And `pooled_auroc`.
9. `weighted_prefix_auc(y, score, prefix_length)`: AUC per prefix length, averaged with weights equal to the number of prefixes at that length; lengths with one class only are skipped and counted.
10. `speedup_bound(p)` = 1 / (1 − p), and the routing-share summary (mean, median, cluster-bootstrap interval).
11. Effect sizes: paired standardised mean difference (with the formula stated), and the difference in percentage points for rates.
12. A power helper: for a paired non-inferiority test with cluster resampling, the margin detectable with 80% power given pilot per-task differences (by simulation from the pilot's empirical paired differences, resampling clusters). Section 12 needs this number.

### `scripts/aggregate.py`

Reads result rows (JSONL) from a folder given on the command line (default `results/`) and writes `summary.md` beside them with **one verdict line per hypothesis (H0 to H5) plus the ceiling check**, each produced by a function that implements the rule in section 9 word for word, and a table of the numbers behind each verdict. It must:
- refuse to produce a verdict when required rows are missing, and say which;
- report void (collapsed) runs and exclusions;
- mark every secondary or exploratory analysis as such;
- work on any folder with the same schema (so it can be run on development folders, where it must stamp the output "DEVELOPMENT DATA, NOT A RESULT").
Define the input schema you need in `reports/stats_notes.md`: field names for method, hypothesis family, dataset, setting (label fraction, training size), seed, unit and cluster identifiers, metric and value. Keep it compatible with the existing rows (config hash, git commit, seed, dataset, method, setting, metric, value) and with per-task run records of the testbed (`runs.jsonl`). The engineers who produce results will be told to follow your schema, so make it small and explicit.

### Tests (no network, fast)

- Every function against a hand-computed small case.
- Coverage by simulation: the cluster bootstrap interval for a mean covers the truth about 95% of the time on clustered data where an unclustered bootstrap under-covers (fixed seeds; tolerance stated).
- `noninferiority` returns each of its three verdicts on constructed distributions; the boundary case is handled as the pre-registration words it.
- `within_task_auroc` is 1, 0 and 0.5 on constructed cases, is invariant to strictly increasing transforms, and ignores tasks without both outcomes.
- `weighted_prefix_auc` equals a direct computation.
- Holm matches a worked example from a textbook case you compute by hand.
- `aggregate.py` on a synthetic results folder produces the expected verdict for each hypothesis in each direction (supported, partly supported, not supported, inconclusive), and refuses when rows are missing.
- Property tests against the Lean statements: AUC invariance under a strictly increasing transform; speed-up bound monotone in p and equal to total time over non-routing time.

## Report back (at most 300 words)

What was built; each place where section 9 was ambiguous and the reading you implemented; the result-row schema; test count and result of `uv run pytest -q tests/test_stats.py tests/test_aggregate.py`; anything in the pre-registration that cannot be computed as written.
