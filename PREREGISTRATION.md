# Pre-registration

Project: JEPA world models for multi-agent orchestration ("Latent Switchboard").
Author: Alex Kapadia. Execution: Claude (Anthropic), an AI system, under the author's direction.

This document has two phases, following the two-phase template for predictive modelling studies (key `hofman2023prereg` in `literature/matrix.csv`).

- **Phase 1** (this text): question, hypotheses, data, splits, metrics, baselines, analysis plan and search spaces. Committed before any model was trained on real data and before any result of the agent pilot was seen.
- **Phase 2** (addendum, section 12): the values that can only be fixed after the ceiling check, and the frozen final configuration. Committed before any router is trained and before any test split is touched.

Hypotheses H0 to H5 are copied from the brief (`MASTER_PROMPT.md`, section 2) and are not edited. Where the literature review showed that a hypothesis needs an operational definition, the definition is given here and marked as ours.

## 1. Status at the time of Phase 1

Done before this commit, none of it involving a model trained on real data:

- Literature review, Stage 1 (469 unique records; `literature/`).
- Synthetic smoke test of the pipeline (`make smoke`).
- Lean proofs of seven mathematical statements (`lean/`).
- Started and still running at the time of this commit: download, parsing and splitting of public data (no modelling), and construction of the agent testbed. The testbed pilot uses training templates only; no pilot number had been reported to the manager when this text was committed.

## 2. Research question and framing

Can a small model trained with a Joint-Embedding Predictive Architecture (JEPA) objective on workflow traces make multi-agent orchestration faster and cheaper without losing task success, and does the JEPA objective do better than simpler learned routers?

The literature review changed the framing, not the question. Routing between agents from a learned state embedding, replacing an LLM decision step with a small model, and choosing actions from per-candidate JEPA predictions are all published. Several controlled studies report that a JEPA objective adds nothing over simpler ones. What we did not find is a JEPA objective used to route between LLM agents, or a matched-control test of whether that objective adds anything over simpler learned routers. This study therefore has two parts:

1. **Build the best framework we can** (development phase), using what the literature says about why earlier attempts failed.
2. **Test it under matched controls** (confirmatory phase), so that any gain can be attributed to the JEPA objective or shown not to be.

A null or negative result is reported as plainly as a positive one.

## 3. Hypotheses (verbatim from the brief)

- **H0:** a JEPA-trained router gives no reliable advantage over existing routers on speed, cost or task success.
- **Ceiling check** (run before anything else on agents): measure the share of wall-clock time and tokens that the supervisor's routing step takes in the testbed. This caps the possible gain. Report it whatever it is. If the share is under 5%, tell Alex before continuing.
- **H1** (primary, orchestration): replacing the LLM supervisor's routing step with the JEPA router keeps end-to-end task success within 2 percentage points (non-inferiority) and cuts median wall-clock time per task by at least the margin fixed in this document. Fix that margin after the ceiling check and before any router is trained.
- **H2** (is it JEPA?): on identical inputs, the JEPA router beats non-JEPA learned routers (logistic regression, gradient-boosted trees, a supervised transformer, masked-event pretraining) on routing accuracy at steps after the first, and when few training traces are available.
- **H3** (representation): on event logs, a linear probe on the frozen JEPA encoder beats the same transformer trained from scratch by at least 0.02 AUC on outcome prediction with 1% and 10% of labels, across 5 seeds.
- **H4** (drift): an encoder pretrained on BPI Challenge 2012 still beats from-scratch when probed on BPI Challenge 2017.
- **H5** (monitoring): JEPA prediction error is higher on failed or misrouted agent runs than on successful ones, using the failure annotations in public trace datasets and scrambled-order controls.

## 4. Development phase and confirmatory phase

- **Development data:** training and validation splits only (event logs: training and validation cases; testbed: training and validation templates; public traces: training and validation task groups).
- **Allowed in development:** any iteration on architecture, objective, decision rule, features and hyperparameters, within the compute budget in section 10. Every development run is logged in `runs/`, never in `results/`.
- **Freeze:** before the confirmatory phase, the final configuration of every method (ours and every baseline) is written to `configs/final/`, its hash and git commit are recorded in section 12, and that commit is pushed.
- **Confirmatory phase:** each frozen method is run once on the test split with the pre-specified seeds. No configuration changes afterwards. Results go to `results/`.
- **Test-split access log:** `results/TEST_ACCESS.md` records every time any process reads a test split, with date, commit and purpose. Unit tests that check split integrity without fitting models are logged once as such.
- Selection of "the best baseline" for any comparison is made on validation data, never on test data.

## 5. Agent testbed (H1, H2, parts of H5)

- **Benchmark:** WorkBench (key `styles2024workbench`): 690 tasks from 69 templates in five domains, MIT licence, scored by comparing the final database state with the ground truth, no LLM judge. A second benchmark (BFCL multi-turn, key `patil2025bfcl`) is a robustness check if compute allows; it carries no hypothesis verdict.
- **System:** one router and five specialist agents (one per domain, each with only its domain's tools). After each specialist turn, control returns to the router, which picks the next specialist or FINISH. Specialists, prompts, tools, model, sampling settings, seeds and step cap are identical in every router condition. Only the router changes.
- **Models:** local open-weight models only. Zero budget is a standing rule of this project.
- **Split:** by template. 40% of templates train, 10% validation, 50% test, stratified by single-domain against multi-domain, shuffled with `random.Random(20261227)` over sorted template identifiers. File: `testbed/splits.json`. The template is also the cluster for all statistics.
- **Routing labels (ours):** at each decision, the acceptable choices are the specialists whose domains the task's ground truth touches and that have not yet had a turn, or FINISH when none remain. Routing accuracy is the share of decisions whose choice is acceptable. This label is derived from the benchmark's ground truth. It marks a route that suffices, not the only good route; this limit is reported.
- **Training traces for learned routers:** runs on training templates under the LLM supervisor and under exploratory routing (random choices), so that different agents are tried in similar states. Reason: logs with one action per state do not identify the effect of choosing a different agent (key `wu202628350`). Every learned router gets the same traces and the same labels.

### 5.1 Ceiling check and headroom check

- **Ceiling:** for the LLM-supervisor system, routing share of wall-clock time = time in routing steps divided by total run time, per task; likewise for tokens. Report mean, median and a template-cluster bootstrap 95% interval. The bound on speed-up from removing routing is 1/(1 − p) (Lean: `speedup_le`).
- **Headroom (added after the literature review):** success and time under `random`, `round_robin`, `llm_supervisor`, `oracle_domains` and `single_agent` on training templates. If the oracle's success exceeds random's by less than 5 percentage points and its median time is within 10%, routing barely matters on this testbed. That would be reported to Alex in the checkpoint file and a second benchmark would be piloted before continuing.
- Both are run on a quiet machine, on mains power, with conditions interleaved in a seeded order.

### 5.2 Router conditions

Floors and references: `random`; `round_robin` (static order); `majority` (most frequent acceptable agent on training data, then FINISH); `task_type_lookup` (nearest training template by task-text embedding, replay its route); `single_agent` (no routing, all tools); `oracle_domains` (upper reference, not deployable).

LLM routers: `llm_supervisor` (worker model routes; the reference for H1); `llm_supervisor_small`; `llm_supervisor_large` (the strongest local model that fits; stands in for the "frontier model" supervisor of the brief, see Deviations).

Learned routers on identical inputs (H2 comparators): `embedding_similarity` (semantic routing: cosine between task-state text embedding and agent descriptions); `knn` on the same embeddings; `markov1` (order-1 over the agent sequence); `logreg` and `gbt` on the same state features; `supervised_transformer` (same encoder as ours, trained end to end on routing labels, no JEPA); `masked_pretrain` (same encoder, masked-event pretraining, then a router head).

Ours: `jepa` (section 6) and its controls: `jepa_random_predictor` (predictor left at random initialisation, key `wang2026guijepa`); `jepa_shuffled_target` (targets permuted within batch, key `reddy202616795`); `jepa_copy_state` (predictor replaced by the identity); `regulariser_only`.

Published competitors: each is recorded as reproduced, adapted or reported-only, with the reason (`literature/topics/t1_routing.md`, question 2). Reported numbers never share a table column with ours.

## 6. The JEPA router (ours)

- **State:** the task text and, for each completed turn, the acting agent, its tool calls (names, status) and its final message. Text fields are embedded by a frozen local sentence-embedding model; identities and statuses are learned embeddings.
- **Encoder f:** a small causal transformer giving one state embedding z_t per decision point.
- **Predictor g:** g(z_t, a) predicts the embedding of the state after candidate agent a has acted.
- **Target:** the embedding of the realised next state from a target encoder whose weights are an exponential moving average of the online encoder (Lean: `ema_mem_segment`), with stop-gradient.
- **Loss:** mean squared prediction error plus the VICReg variance and covariance penalties (key `bardes2021vicreg`, Equations 1 to 4; Lean: `varPenalty_eq_zero_iff`, `covPenalty_eq_zero_iff`). SIGReg replaces them in an ablation.
- **Decision rule:** candidates are enumerated. The development phase chooses one of the following on validation data, and the choice is frozen in section 12:
  1. *value head:* a head trained on realised next-state embeddings to predict task success and remaining steps; the router scores each candidate by the head's output on the predicted embedding;
  2. *latent classification:* a head over the candidate's predicted embedding trained with cross-entropy on the routing label.
  Goal distance is not used: a workflow has several valid end states, and goal distance can mis-order actions even with a perfect predictor (key `laitenberger202635332`).
- **Fallback:** if the margin between the top two scores is below a threshold chosen on validation data, the router defers to the LLM supervisor. The margin is available at decision time; prediction error is not. Fallback rate is reported. Whether the frozen H1 configuration uses fallback is decided in development and recorded in section 12.
- **Collapse:** embedding standard deviation and participation ratio are logged every epoch. A run whose mean embedding standard deviation falls below 0.05 is void and is reported as void.

## 7. Event logs (H3, H4)

- **Primary logs:** BPI Challenge 2012 and BPI Challenge 2017 (4TU.ResearchData). **Robustness logs** (no hypothesis verdict): other public logs obtained in Stage 3, listed in `data/README.md`.
- **Outcome labels:** those of the outcome-oriented benchmark (key `teinemaa2019outcome`): the last offer-state event sets the label; three one-against-rest tasks per log (accepted; declined or refused; cancelled); cases ending in none of these are dropped.
- **Prefixes:** a prefix of length k is the first k events. Every prefix ends strictly before the first event that reveals the label. All prefixes of a case stay on one side of every split.
- **Split:** the strict temporal split (key `weytjens2021leakage`): cases ordered by start; last 20% test; validation is the last 20% of the remaining period; a training case must end before validation starts and a validation case before test starts; boundary-overlapping cases are dropped; the paper's debiasing of the end of the log and of the start of the test set, and its handling of extreme case lengths, are applied as the paper describes them. (An independent check of our literature notes found that the paper does not debias the ends of the training set; we follow the paper, not the earlier note.) Published AUC values do not use this split, so every baseline is re-run under it.
- **Label fractions:** 1%, 10% and 100% of training cases, stratified by label, nested across fractions for a seed. Model selection sees only the same fraction of validation labels.
- **Metric:** AUC per prefix length, averaged over prefix lengths weighted by the number of prefixes (as in the benchmark), then averaged over the three tasks of a log. AUC is invariant to strictly increasing score transforms (Lean: `auc_comp_strictMono`).
- **Arms, all re-run by us:** majority class; last-activity count model; logistic regression and gradient-boosted trees on aggregated prefix features; random frozen encoder plus linear probe; the same transformer trained from scratch on the labelled fraction (the H3 comparator); masked-event pretraining plus probe; next-event pretraining plus probe; a BYOL-style Siamese method re-implemented from the paper with corrected prefixes (key `vanstraten2025siamsa`; its released code is not reused because it leaves label events in the input and has no licence); JEPA plus probe (ours); JEPA controls as in section 5.2. Pretraining uses unlabelled training cases only. Published ProcessTransformer figures are quoted only as a sanity reference, in a separate column marked "reported".
- **H4 input representation:** activity names differ between the two logs, so the transfer model represents each activity by a frozen text embedding of its name plus a learned projection, and uses no resource identity. Its from-scratch comparator uses the same representation. The encoder is pretrained on BPI 2012 and frozen; the probe is fitted on BPI 2017 labels.

## 8. Agent traces and monitoring (H5)

The literature shows that pooled comparisons of failed and successful runs mostly measure task difficulty (key `esfandyaridoulabi2026disentangling`) and that failed runs are often shorter. H5 is therefore operationalised as follows (ours):

- **Score:** mean JEPA prediction error over the first k steps of a run, with k fixed in section 12 from development data. Fractions of run length are not used. The model is trained on successful runs from training task groups only.
- **Primary test:** within-task AUROC: over pairs of runs of the same task with different outcomes, the probability that the failed run has the higher score. Interval by bootstrap over tasks.
- **Datasets:** primary public dataset MAADBench-Full (key `ma2026maadbench`; natural failures, repeated tasks, both outcomes), subject to the data engineer confirming its licence and counts; and our own testbed traces with repeated runs per task. AFTraj-2K is secondary, with natural and injected failures reported separately. Pooled AUROC is reported as secondary only.
- **Misrouted steps:** on our testbed, a step is misrouted if the chosen agent was not acceptable (section 5). Test: prediction error at misrouted steps against correctly routed steps, within task.
- **Scrambled-order control:** the same traces with step order permuted; the score should be higher on scrambled traces than on intact ones.
- **Trivial baselines the JEPA score must beat to count:** steps so far, acting-agent identity, order-1 Markov surprise, Mahalanobis distance of mean text embeddings, random. **Learned comparator:** a next-step embedding predictor without the JEPA target encoder (after key `shen2025masc`).

## 9. Decision rules for each hypothesis

All intervals are 95%. "Cluster bootstrap" resamples templates (testbed), tasks (traces) or seeds (event logs) with 20,000 resamples, keeping all repeats of a unit together.

- **Ceiling check:** reported whatever it is. Under 5% of wall-clock time: reported to Alex in the checkpoint file, and H1's time criterion is declared unreachable.
- **H1.** Reference: `llm_supervisor`. Both parts are needed.
  - *Success:* difference in success rate (ours minus reference), tasks paired, repeats averaged within task, one-sided 95% lower bound by template-cluster bootstrap. Non-inferior if the bound is above −2 percentage points. Inferior if the two-sided upper bound is below −2. Otherwise inconclusive. The same test at a 5-point margin is reported as secondary.
  - *Time:* reduction R = 1 − (median over tasks of our time) / (median over tasks of the reference time), repeats averaged within task. Met if the one-sided 95% lower bound of R is at least M. **Rule for M, fixed now:** M is half of the median routing share of wall-clock time measured in the ceiling check. The number is entered in section 12.
  - *Power, stated in advance:* a 2-point margin cannot be tested with adequate power on 345 test tasks. With illustrative variances a design of this size supports a margin of roughly 6 to 8 points (`literature/topics/t8_eval_method.md`, question 6). An inconclusive result on success is therefore a likely outcome and will be reported as inconclusive, not as support. Pilot variances replace the illustrative ones in section 12.
- **H2.** Metric: routing accuracy at decisions after the first, on test templates, evaluated offline on held-out traces and confirmed live for the routers in H1. Training sizes: traces from 4, 8, 16 and all training templates; "few" means 8. For each of the four named comparators (logistic regression, gradient-boosted trees, supervised transformer, masked pretraining) and each of the two settings (all, few): paired difference with template-cluster bootstrap interval, Holm-corrected over the eight tests. **Supported** if all eight differences are positive with corrected intervals excluding zero. **Partly supported** if this holds in one setting only. **Not supported** otherwise. The controls `jepa_random_predictor`, `jepa_shuffled_target` and `jepa_copy_state` are reported beside it: if `jepa` does not beat them, any gain is not attributed to learned dynamics.
- **H3.** Per log and per label fraction: difference in the section 7 metric between the JEPA probe and the from-scratch transformer, 5 seeds (0 to 4; each seed sets initialisation and the labelled subset). **Supported** for a log if, at both 1% and 10%, the mean difference is at least 0.02 and the paired-seed interval excludes zero. The overall verdict is "supported" only if this holds on both primary logs, "partly supported" if on one. *Power, stated in advance:* with 5 seeds the interval half-width is 1.24 times the standard deviation of the paired differences, so a 0.02 difference is detectable only if that standard deviation is below about 0.016. A pre-specified secondary analysis uses 5 pretraining seeds by 10 label-subset draws with a two-level bootstrap, and a bootstrap over test cases.
- **H4.** Same metric on BPI 2017, encoder pretrained on BPI 2012 against from-scratch with the same input representation. **Supported** if the mean difference is positive with the paired-seed interval excluding zero at both 1% and 10%.
- **H5.** **Supported** if, on the primary public dataset, the within-task AUROC of the JEPA score has an interval excluding 0.5 and exceeds the best trivial baseline's, and the scrambled-order control behaves as expected. Results on our testbed (failed runs and misrouted steps) and on the secondary dataset are reported beside it and can downgrade the verdict to "partly supported" if they disagree.
- **H0** is retained unless H1 or H2 is supported.
- **Multiple comparisons:** Holm correction within each hypothesis family (H1: two tests; H2: eight; H3: four; H4: two; H5: one primary). Secondary analyses and ablations are labelled exploratory and uncorrected.

## 10. Hyperparameter search and budgets

- Selection uses validation data only, with the same budget for every pretraining method: 12 configurations drawn at random with seed 20261227 from the space below, each trained once with seed 0; the best by validation score is then run with all seeds.
- **Space (encoder and JEPA):** width {32, 64, 128}; depth {2, 4}; heads 4; dropout {0, 0.1}; learning rate {3e-4, 1e-3}; batch 256; EMA rate {0.99, 0.996}; prediction horizons {1, (1, 2, 3)}; weights (prediction, variance, covariance) {(25, 25, 1), (1, 1, 0.04)}; up to 50 epochs with early stopping on validation loss. Masked, next-event and BYOL-style pretraining use the same encoder space plus their own single parameter (mask rate {0.15, 0.3}; augmentation strength {low, high}).
- **Supervised transformer:** same encoder space, 12 configurations per label fraction.
- **Classical models:** gradient-boosted trees with learning rate {0.03, 0.1}, depth {3, 6}, iterations by early stopping; logistic regression with C in {0.01, 0.1, 1, 10}.
- **Linear probe:** logistic regression, C in {0.01, 0.1, 1, 10} chosen on the allowed validation labels.
- **Stage 8 sweeps** (exploratory, validation data): embedding width {2, 4, 8, 11, 16, 32, 64, 128, 256} with participation ratio (Lean: `participationRatio_bounds`); horizons; EMA rate; regulariser type and weight; depth; prefix length; amount of pretraining data; number of agents. The full sweep is reported.
- **Compute:** one laptop (Apple M5 Pro, 24 GB). Budgets per stage are estimated before each long job and logged.

## 11. Exclusions, failures and stopping

- A run that crashes inside the agent system, exceeds the step cap or times out counts as a task failure and its time is the time used.
- A run lost to infrastructure (server crash, machine sleep) is re-run once with the same seed and logged. If it is lost again it is excluded from all conditions for that task and reported.
- Sample sizes are fixed in section 12. There is no optional stopping and no extra runs after results are seen.
- Void runs (collapse) are reported and not replaced by a different configuration.
- Timing: warm-up excluded, conditions interleaved in a seeded order, mains power, no other heavy process; cold and warm cache behaviour reported.

## 12. Phase 2 addendum

To be completed after the ceiling check and before any router is trained or any test split is touched. Until then this section is empty by design.

- Worker and router models (tags, digests, quantisation, context length):
- Ceiling check result (routing share of time and tokens, with intervals):
- Headroom check result:
- H1 time margin M (half of the median routing share):
- Step cap; repeats per task; number of test tasks; pilot variances; achievable non-inferiority margin at 80% power:
- H5 prefix length k: at most 4; the value is chosen on development data and entered here at the freeze (see 12.1).
- Sentence-embedding model:
- Frozen final configurations (`configs/final/`), hashes and git commit:

### 12.1 H5 design on MAADBench-Full, fixed on 2026-12-27 before any model saw the traces

What was known when this was written: dataset counts and the trivial baselines in `data/TRACES.md` (for example, "the failed run has fewer steps" gives a within-task AUROC of 0.807 over whole runs). No learned model had been fitted to any trace.

- **Split:** by room, with rooms that share a clue problem kept together, so that no clue problem occurs on two sides. File `configs/splits/maadbench.json`, written by `scripts/make_trace_splits.py` (seed 20261227), which reads no outcome. One linked set holds 85 of the 100 livecodebench rooms and cannot be divided; it is placed in the test split. Result: 69 rooms train (58 gsm-hard, 11 livecodebench), 16 validation (12, 4), 115 test (30, 85). The test split is therefore mostly livecodebench and the training split mostly gsm-hard. This is a harder test than a random split of rooms and is reported as such.
- **Unit of analysis:** the task is clue domain by room by model by tool condition; its repeats differ in temperature. Pairs are runs of one task with different outcomes.
- **Inputs:** the placeholder steps that the benchmark's checker inserted are removed (they act as failure labels). The `notes` field is never a model input.
- **Prefix:** the score uses the first k steps only, with k at most 4, because step 5 of a one-puzzle room states the outcome. k is chosen on development data.
- **Primary analysis:** all test tasks with mixed outcomes. **Sensitivity analyses, pre-specified:** (a) excluding runs in which a model call timed out; (b) per clue domain; (c) per worker model.
- **Baselines at the same prefix:** acting-agent sequence (order-1 Markov surprise), Mahalanobis distance of the mean text embedding, text length of the prefix, random, and the learned comparator of section 8. "Number of steps so far" is constant at a fixed k and is reported for whole runs only, as context.
- **Verdict:** as in section 9. In addition, a supervised probe on the same prefix (logistic regression on mean text embeddings, trained on training-room outcomes) is reported as a reference for how much outcome signal the first k steps contain at all. It is not one of the baselines the score must beat, because it uses failure labels and the score does not.

### 12.2 Readings of section 9 fixed in code on 2026-12-27, before any test-split result existed

The decision rules were implemented in `src/eventjepa/stats.py` and `scripts/aggregate.py` before any confirmatory run. Writing them as code showed places where section 9 could be read in two ways. The readings below are the ones implemented. Each is the stricter of the available readings unless stated. The full list of sixteen is in `reports/stats_notes.md`.

- **Ceiling:** H1's time criterion is declared unreachable if the mean or the median routing share of wall-clock time is under 5%. The median for M is taken over tasks, with repeats averaged within task first.
- **Holm:** applied on top of each stated bound in H1, H3 and H4, using two-sided bootstrap p-values (t-test p-values for H3 and H4). This is stricter than the bounds alone. Every report also says what the verdict would be without it.
- **H1 combination:** supported if success is non-inferior and the time criterion is met; not supported if success is inferior or the time criterion is not met; otherwise inconclusive.
- **H2:** tasks are weighted by their number of scored decisions; the verdict uses offline rows from the learned router alone, with no fallback to the LLM. Live accuracy is shown beside it.
- **H3, H4:** the paired t-interval over the five seeds decides (it is the wider one and matches the power statement). A cell with a void seed does not pass.
- **H5:** "exceeds the best trivial baseline's" is read as: the paired 95% interval of the difference in within-task AUROC is above zero against each trivial baseline at the same prefix. The scrambled-order control passes if the mean paired difference, scrambled minus intact, has an interval above zero.
- **H5, what can downgrade the verdict:** only our own testbed results (failed runs and misrouted steps), as section 9 says. **AFTraj-2K cannot change the verdict:** it has only 7 tasks with both a success and a natural failure, and its injected failures are edited copies of safe runs. It is reported as description only. (Section 9 named "the secondary dataset" as able to downgrade; this narrows that, and is recorded here before any model was fitted to AFTraj-2K.)
- **H5, added sensitivity analysis:** tasks of one room share puzzles, so an interval from resampling tasks may be too narrow. The within-task AUROC is also reported with a bootstrap over rooms. If the room-level interval includes 0.5, the verdict is at most "partly supported".
- **H0:** a "partly supported" H2 does not count as support.
- **H3 secondary analysis over test cases:** confirmatory runs store per-prefix predictions so that this bootstrap can be computed.

### 12.3 Extended test data, fixed on 2026-12-27 before any test-split result existed

On 2026-12-27 the author judged the planned test data far too small. At that moment no model had been scored on any test split, and no router had been trained. The additions below were fixed then. They enlarge the evidence; they do not replace the Phase 1 rules, and the Phase 1 verdicts are still reported exactly as written.

**Event logs (H3, H4).**
- *More logs.* Road Traffic Fines and Sepsis (on disk), and, as far as each can be obtained with a checksum equal to the one its repository publishes: Hospital Billing, BPI Challenge 2019, BPI Challenge 2015 (five logs), BPI Challenge 2020 (five logs), BPI Challenge 2018, BPI Challenge 2011 and Helpdesk. The final list is entered at the freeze. A log that cannot be verified is left out and named.
- *Final list, entered on 2026-12-27 from the data alone (case counts, checksums, splits; no model result):* obtained and verified: Hospital Billing, BPI 2019, BPI 2015 (five logs taken together), the five BPI 2020 logs, BPI 2018, BPI 2011. Not obtained: Helpdesk. Under the strict split BPI 2018 has no feasible split and BPI 2011 keeps 13 training cases, so both are left out. **Inclusion rule for the extended verdict:** a log counts if its strict split leaves at least 2,000 training cases and at least 1,000 test cases. That gives nine logs: BPI 2012, BPI 2017, Road Traffic Fines, Hospital Billing, BPI 2019, BPI 2015, and BPI 2020 domestic declarations, payment requests and travel permits. Sepsis, BPI 2020 international declarations and BPI 2020 prepaid travel cost are too small for the rule and are reported as description only. Cells of the extended verdict: next activity and remaining time on each of the nine logs (18 cells), and outcome on the five of them that have benchmark labels (BPI 2012, BPI 2017, Traffic Fines, Hospital Billing, BPI 2015; tasks of a log averaged): 23 cells in all. Test sizes range from 1,116 cases (BPI 2015) to 86,905 cases (BPI 2019). Known weaknesses, stated in the paper: in BPI 2015, 51% of events share the previous event's timestamp, so next-activity labels there are partly arbitrary; for two BPI 2020 logs our case counts differ from the split paper's table for a reason we could not find.
- *More tasks.* Besides the outcome tasks, every log gets two label-rich tasks that are standard in the field: next activity (multi-class; accuracy and macro-F1; floor: most frequent next activity given the last activity) and remaining time (regression; mean absolute error in days; floor: median remaining time of training prefixes). Every case carries these labels, so 1% of training cases is a workable number on every log.
- *Same protocol.* The strict temporal split, the prefix rules, the label fractions, the arms, the seeds and the selection rule of sections 7 and 10 and deviation 8 apply unchanged. To keep compute bounded, hyperparameters are searched on the two primary logs only; every other log uses, for each arm, the configuration selected on BPI Challenge 2017. This is the same for every arm.
- *Verdicts.* (1) **H3 as pre-registered:** outcome tasks on BPI 2012 and BPI 2017, section 9 rule. (2) **H3 extended**, reported beside it: for each log and task type, the section 9 rule with the task's own metric (a difference of at least 0.02 in AUC for outcome; for next-activity accuracy at least 0.02; for remaining time a reduction in mean absolute error of at least 2% of the from-scratch error), at both 1% and 10%, paired over the five seeds. The extended result is stated as "holds on m of n log-and-task cells", with Holm correction over the n cells, and with every cell shown. No cell is dropped after results are seen. (3) The paper's headline for H3 uses both: if the pre-registered verdict and the extended count disagree, the abstract says so.
- H4 keeps its pre-registered pair (2012 to 2017). Transfer to further logs is exploratory.

**Agent testbed (H1, H2).** All 345 WorkBench test tasks are used. The additions below were chosen from an independent vetting of public data (`literature/data_scout_agents.md`) and fixed on 2026-12-27, before any router was trained and before any model of ours read these data.

- *Second live benchmark: BFCL multi-turn* (Berkeley function-calling leaderboard, version 4, Apache-2.0; repository commit `6ea57973`): 200 independent base conversations over 8 tool classes, each also in three perturbed variants (missing function, missing parameter, long context), scored by program from the final state and the responses. The cluster is the base conversation. Split by base conversation, 40% train, 10% validation, 50% test, with the same seed and procedure as section 5. One specialist per tool class; everything else as section 5. It first passes the same pilot as WorkBench on training conversations (ceiling and headroom). If the headroom rule fails there (oracle minus random under 5 points and time within 10%), it is reported as failing and not used for verdicts. Otherwise H1 and H2 are evaluated on it with the section 9 rules and reported as **H1-BFCL** and **H2-BFCL** beside the WorkBench verdicts. The headline verdicts stay those on WorkBench; if a BFCL verdict disagrees, the abstract says so. Known limits: reference routes touch at most two classes; aggregate published scores of eight models were seen during vetting.
- *More decisions for H2, offline: the WorkBench authors' published runs* (MIT; file `data/results/item_level_results.csv.gz` at the pinned commit; run group `revisited_2026`): 8,160 runs. Each run is one agent choosing among tool domains, turn by turn. Rows on our training and validation templates may be used in development, including as extra training traces if every learned router gets the same ones. Rows on test templates are read only in the confirmatory phase. There, each frozen learned router is scored on the decision points of the published test-template runs with the section 5 routing label, and the result is reported as **H2-published** with the section 9 rule. These are decisions of other models' agents, replayed; this is stated.
- *Second dataset for H5: Nebius SWE-rebench OpenHands trajectories* (CC BY 4.0; revision `35455389`): 67,074 runs of one coding agent on 6,306 tasks, median 10 runs per task, outcome from the benchmark's tests (`resolved`), 1,741 tasks with both outcomes. Single-agent runs, stated as such. Split by repository (the cluster), 50% train, 15% validation, 35% test, seeded 20261227, reading no outcome. Fields that reveal the outcome (`exit_status`, `model_patch`, `gen_tests_correct`, `pred_passes_gen_tests`) are never model inputs. The score uses the first k steps, k chosen on development data from {5, 10, 20}. Same statistic, baselines, controls and sensitivity analysis (bootstrap over repositories) as section 12.1. Reported as **H5-SWE** beside the MAADBench verdict; if they disagree, the abstract says so.
- *Three worker sizes.* On 2026-12-27 the author fixed the primary worker as the 9-billion-parameter model (`qwen3.5:9b-q4_K_M`) and asked that the experiments also be run with the two smaller models of the same family (`qwen3.5:4b`, `qwen3.5:2b`). The headline H1 and H2 verdicts use the 9B worker. For each smaller worker, the whole system uses that worker (specialists and LLM supervisor), the learned routers are retrained on that system's own training-template traces with the configurations frozen for the 9B system (no new search), and the conditions `llm_supervisor`, `jepa`, `random`, `round_robin`, `oracle_domains` and `single_agent` are run on all test tasks. The section 9 rules are applied and reported as **H1-4B** and **H1-2B** beside the headline, each with its own ceiling check and time margin from that system's training-template pilot. If a smaller worker fails the headroom rule in its pilot, that is reported and its H1 line reads "not testable". Disagreement between sizes is stated in the abstract.
- A third benchmark (AppWorld) and further trace sets are listed in the vetting note; they are not used unless added here before the freeze.

## Deviations

Recorded as they occur, with reasons. None of these was made after seeing a result it could affect.

1. **Frontier-model supervisor.** The brief asks for an LLM supervisor with a frontier model. Alex ruled out all spending on 2026-12-27. The condition is replaced by the strongest open-weight model that runs on the laptop (`llm_supervisor_large`). The paper's limitations state that no frontier model was tested.
2. **Prototype.** The prototype `jepa_eventlog.py` named in the brief was not in the repository and was rebuilt from the brief's description.
3. **Checkpoints.** Alex instructed fully autonomous operation on 2026-12-27. Checkpoint reports are written to `reviews/checkpoints/` and the work continues without waiting for approval. This pre-registration was therefore not approved by Alex before runs began.
4. **Order of stages.** The Lean proofs (Stage 11) were done early. Data download and testbed construction started before this commit; neither involves model training, and no pilot number was known when Phase 1 was committed.
5. **Operational definitions.** H2's routing label, H3's averaged metric, H5's within-task test and the headroom check are our additions, made because the literature review showed the plain versions to be confounded or undefined. The hypotheses themselves are unchanged.
6. **LightGBM** was replaced by scikit-learn's histogram gradient boosting because LightGBM needs a system library that is not installed.
7. **pm4py** is used only as a development cross-check for our own XES reader, because pm4py is AGPL-licensed.
8. **Validation labels for model selection at 1%** (recorded 2026-12-27, before any model was trained on real data). Section 7 says model selection sees the same fraction of validation labels as of training labels. The data showed this to be unworkable on BPI 2012: only cases with an offer event carry a label (4,685 of 13,087), which leaves 1,534 labelled training cases and 274 labelled validation cases, so 1% is 15 training cases and 2 validation cases. Rule from now on: at label fraction f, model selection for every arm uses the validation subset at fraction max(f, 10%). At 1% all arms therefore select on the 10% validation subset (27 cases on BPI 2012). This gives every arm, including the from-scratch comparator, the same small extra help, and it is stated in the paper. The 1% training budget is unchanged (15 cases on BPI 2012), so results at 1% on BPI 2012 will be noisy; they are reported as they are.
9. **Source of the event-log files.** On 2026-12-27 the 4TU.ResearchData file host returned errors for every file. The files were taken from Internet Archive captures of 4TU's own download addresses and accepted only when their size and MD5 equal the values published in the 4TU deposit. Hospital Billing and BPI Challenge 2015, planned as robustness logs, were not obtained; the robustness logs are Sepsis and Road Traffic Fines.
10. **Prefix cut stricter than the benchmark.** The benchmark script leaves some label-revealing events in the input (for example the other release types in Sepsis, and payments in negative Traffic Fines cases). We cut every case strictly before the first event that reveals its label, by time. For the loan logs this means the last offer event or any earlier event that states the outcome of the application. Our numbers are therefore not comparable with published AUC values, which is one more reason they appear only in a separate "reported" column.
11. **Larger test data.** Required by the author on 2026-12-27, after Phase 1 and before any test-split result. See section 12.3. The Phase 1 verdict rules are unchanged and still reported; the extended evaluation is reported beside them with its own pre-specified rule.
