# Test-split access log

Every read of a test split is recorded here: date, who, what was read, why, and whether any model output was computed on it. Development runs must not appear here. A confirmatory run appends its own line automatically.

| Date (UTC) | By | What was read | Why | Model output on test data? |
|---|---|---|---|---|
| 2026-12-27 | Data engineer (event logs), data pipeline tests and `scripts/data_stats.py` | Case identifiers, timestamps and outcome labels of the test splits of BPI 2012, Sepsis and Traffic Fines | Split integrity tests (no case on two sides, prefix cut, counts against the published tables) and the dataset description in `data/stats/` (case counts, positive counts, prefix counts) | No. No model was trained or scored. |
| 2026-12-27 | Data engineer (agent traces), `scripts/trace_stats.py` | Outcome labels of all runs in MAADBench-Full, AFTraj-2K, Who&When and MAST (these datasets have no split yet) | Dataset description and the trivial baselines reported in `data/TRACES.md` (majority, Markov, step count) | Trivial baselines only (no learned model of ours). Their values informed the Phase 2 conditions on H5 and are disclosed there. |
