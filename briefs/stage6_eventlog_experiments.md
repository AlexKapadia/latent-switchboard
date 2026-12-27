# Brief for the experiment engineer: event-log experiments, development phase (Stages 5 and 6, H3 and H4)

You are an experiment engineer on a research project. You work alone and share no context with anyone. The manager will rerun your tests and inspect your outputs. Report honestly: the project wants to know what is true, and a result where our method loses is as useful as one where it wins. Never tune anything on test data; in this task you must not read the test split at all.

## Goal

Implement every arm of the event-log study, run the pre-registered hyperparameter search on training and validation data only, and hand back frozen-ready configurations plus a development report. A separate confirmatory run on the test split happens later, after the manager freezes the configurations.

## Read first

- `PREREGISTRATION.md`, sections 4, 7, 9 (H3, H4), 10 and 11. They are binding. If something there is impossible or ambiguous, do not improvise silently: choose the most conservative reading, do it, and list it in your report under "Deviations".
- `literature/topics/t6_process_mining.md` sections 4 and 5, `literature/topics/t4_jepa.md` section 5 (questions 2 to 6: exact formulae, sceptical evidence, defaults), and `literature/corrections.csv`.
- `src/eventjepa/` as it stands: `realdata.py` and `xes.py` (real logs, outcome labels, strict temporal split, prefix cut, label fractions; written by the data engineer), `data.py`, `model.py`, `objectives.py`, `probe.py`, `baselines.py`, `train.py`, `pipeline.py`, `metrics.py`. Read the data engineer's notes in `data/README.md`.

## Where things are

- Repository: `/Users/kapadia/dev/JEPA Multi Agent Orchestration ` (the folder name ends in a space; always quote the path). Python through `uv run`. Run `make test` before you start and after you finish.
- Hardware: Apple M5 Pro, 18 cores, 24 GB. **Use the CPU, with at most 8 threads, for all training in this task.** The GPU is busy with another engineer's timing measurements, and one device for every arm keeps the comparison fair.
- A local embedding model is needed for the H4 input representation. Use Ollama (already running on `http://127.0.0.1:11434`; do not restart it) with a small open embedding model such as `all-minilm` (all-MiniLM-L6-v2). Pull it if absent, record tag and digest, embed the activity-name strings once and cache them under `data/processed/embeddings/`. Keep these calls few; the server is shared.

## Files you own

`src/eventjepa/pretrain.py` (new), `src/eventjepa/eventlog_experiment.py` (new), `scripts/run_eventlog.py`, `configs/eventlog/**`, `tests/test_eventlog_*.py`, `reports/dev_eventlog.md`. You may extend `model.py`, `objectives.py`, `probe.py`, `baselines.py`, `train.py` and `metrics.py`, keeping existing tests green. Do not change `realdata.py`, `xes.py` or the splits; if you find a bug there, report it. Touch nothing else. No git commands that change state. Development outputs go to `runs/dev_eventlog/`. Never write to `results/`.

## Guard on the test split

`results/TEST_ACCESS.md` already exists and records the data engineer's integrity checks. Implement, and test, a guard: any code path that loads test-split cases or labels requires an explicit `--confirmatory` flag, a configuration under `configs/final/`, and appends a line to `results/TEST_ACCESS.md`. Without the flag it raises. You implement this path but **do not run it**. Your development runs must be unable to touch test data.

## Arms (all on identical splits, prefixes and label subsets)

Classical:
1. `majority`.
2. `last_activity`: outcome rate given the last activity of the prefix, from training counts.
3. `logreg_agg` and `gbt_agg`: logistic regression and histogram gradient-boosted trees on aggregated prefix features (activity counts, resource counts or their top-k, time features), following the aggregation encoding of the outcome benchmark.

Encoders (one architecture: the causal transformer in `model.py`; the embedding at position k is the representation of the prefix of length k):
4. `random_encoder_probe`: untrained encoder, linear probe.
5. `supervised_scratch`: the same transformer trained end to end on the labelled fraction. This is the H3 comparator.
6. `jepa_probe` (ours): future-latent prediction with an exponential-moving-average target encoder and stop-gradient, mean-squared prediction error, VICReg variance and covariance penalties with the formulae of the VICReg paper as recorded in `t4_jepa.md`; horizons as in the search space. Frozen encoder, linear probe.
7. `masked_probe`: masked-event modelling (predict masked activity and resource, and time features) on the same encoder; frozen; probe.
8. `next_event_probe`: next-activity prediction pretraining; frozen; probe.
9. `byol_probe`: a BYOL-style Siamese method re-implemented from the paper of van Straten and colleagues (key `vanstraten2025siamsa`): two augmented views of a prefix, one predicts the other's embedding from a target encoder. Open the paper for the augmentations. Do not copy the released code: it has no licence and leaves label events in its inputs. Our prefixes already stop before the label event.
10. Controls for our method: `jepa_random_predictor` (predictor frozen at its random initialisation while the encoder trains), `jepa_shuffled_target` (targets permuted within the batch), `regulariser_only` (variance and covariance penalties with no prediction loss), and `jepa_sigreg` (SIGReg in place of the VICReg penalties; an ablation, with the formula of the LeJEPA paper as recorded in `t4_jepa.md`, noting the discrepancies listed there).

Pretraining uses unlabelled training cases only. Every probe is a logistic regression on the frozen embedding of each prefix position, fitted on prefixes of the labelled training cases, with its regularisation strength chosen on the allowed validation labels.

H4 (transfer): the input variant in which each activity is represented by the frozen text embedding of its name plus a learned projection, with no resource identity. Pretrain on BPI Challenge 2012, freeze, probe on BPI Challenge 2017; compare with `supervised_scratch` on BPI 2017 using the same input variant. Because the target is BPI 2017, pretraining may use all of BPI 2012; say what you used. Also run arms 4 to 8 in this variant so that transfer can be compared with pretraining on the target log itself.

## Protocol

- Logs: BPI Challenge 2012 and BPI Challenge 2017 are primary (`realdata.load("bpic2012")`, `realdata.load("bpic2017")`; statistics in `data/stats/`). The robustness logs are Sepsis and Road Traffic Fines. Run the same pipeline on Sepsis as a secondary check only if the primary runs fit the budget. Leave Traffic Fines out of this task: its validation split has 15 positives in 12,459 cases, which cannot support selection.
- Tasks: three one-against-rest outcomes per primary log. One pretrained encoder per log serves all three tasks.
- Label fractions: 1%, 10%, 100%, from the data engineer's deterministic, nested, stratified function (`realdata.label_fraction`). **Validation labels for selection (PREREGISTRATION deviation 8, binding):** at label fraction f, every arm selects on the validation subset at fraction max(f, 10%). The reason: on BPI 2012 only cases with an offer carry a label (1,534 labelled training cases, 274 labelled validation cases), so 1% is 15 training cases and 2 validation cases. The training budget at 1% stays at 1% (15 cases on BPI 2012; 151 on BPI 2017). Expect noisy results at 1% on BPI 2012 and report them as they are. A labelled subset may lack a class for some task; handle that case explicitly (the probe then predicts the base rate) and count how often it happens.
- `probe.py` and `baselines.py` currently select on all validation labels. Change them to follow the rule above, with a test.
- Prefix lengths: 1 to L, where L is the smaller of 40 and the 90th percentile of usable prefix length among training cases, per log. Record L.
- Metric: AUC per prefix length, averaged over prefix lengths weighted by the number of prefixes, then averaged over the three tasks. Also store per-task and per-prefix-length values.
- Search: exactly as `PREREGISTRATION.md` section 10. Twelve configurations per pretraining method drawn with seed 20261227, each trained once with seed 0, selected by validation score at the 10% label fraction (mean over the three tasks). Same budget for every pretraining method and for `supervised_scratch` per label fraction. Write the sampled configurations to `configs/eventlog/search/` before running them.
- After selection, run the chosen configuration of every arm with seeds 0 to 4 on **validation** data and report mean and spread. This is the development estimate, not a result.
- Log embedding standard deviation (minimum and mean) and participation ratio every epoch. A run whose mean embedding standard deviation falls below 0.05 is void; report it as void and do not replace it with another configuration.
- Every run appends rows to `runs/dev_eventlog/results.jsonl` with the fields used by `scripts/run_experiment.py` (config hash, git commit, seed, dataset, method, setting, metric, value, wall seconds, device, collapsed) plus `split: "val"`.

## Known data facts (from the data engineer, checked by the manager)

- BPI 2012: 13,087 cases, 262,200 events, 36 activities; split 5,080 / 1,404 / 2,468 cases (train / validation / test); labelled 1,534 / 274 / 1,098. All training cases, labelled or not, may be used for pretraining.
- BPI 2017: 31,509 cases, 1,202,267 events, 26 activities; split 15,162 / 4,281 / 7,902; all training and validation cases are labelled.
- Prefixes stop strictly before the first event that reveals the label, by time. Do not add events back.
- In 489 cancelled BPI 2012 cases a work-item completion is logged under two seconds before the cancellation and stays visible. Leave it; it is recorded as a limitation.
- The data module's `PreparedLog` has `prefixes(task)`, `labels(task, part)` and `case_events(part)`. Asking for the test part must go through your guard.

## Budget

Before the search, time one configuration of each method on each log and write the projected total into your report. Aim for at most about four hours of compute for the whole task. If the projection exceeds that, keep all arms and both primary logs, and reduce in this order: robustness logs, maximum epochs (with early stopping), then training subsample for BPI 2017 pretraining. Record every reduction. Start long jobs as background processes that write progress to a log file, and check on them.

## Tests (pytest)

- Each pretraining objective decreases its loss on a tiny synthetic log and does not collapse.
- Masking never reveals the masked token to the loss; the shuffled-target control really permutes targets; the random-predictor control leaves predictor weights unchanged after training steps.
- Probe and supervised training see exactly the labelled subset for the fraction, and validation selection sees only the allowed validation labels.
- The test-split guard raises without the flag.
- With shuffled training labels the probe gives AUC within 0.05 of 0.5 on synthetic data.
- The configuration sampler is deterministic for the seed.
- The H4 input variant gives identical encodings for the same activity name in both logs' vocabularies.

## Deliverables

1. Code and tests as above; `make test` green.
2. `configs/eventlog/selected/<log>/<method>.yaml`: the selected configuration of every arm, ready for the manager to copy to `configs/final/`.
3. `reports/dev_eventlog.md`: what was run, timing, the validation tables (every arm, both logs, three label fractions, mean and spread over five seeds), the search tables (all twelve configurations per method, not only the best), collapse diagnostics, the H4 development table, deviations, and anything that looks wrong. State plainly whether our method leads, ties or trails each comparator on validation data. No test numbers.

## Report back (at most 500 words)

Compute used; the validation table for 1% and 10% labels on both primary logs for the main arms; where `jepa_probe` stands against `supervised_scratch`, `masked_probe`, `gbt_agg` and its own controls; void runs; H4 on validation; every deviation; and anything you suspect is a bug or a leak.
