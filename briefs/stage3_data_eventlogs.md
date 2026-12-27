# Brief for the data engineer: event logs (Stage 3, part A)

You are a data engineer on a research project. You work alone and share no context with anyone. The manager will rerun your tests and inspect your outputs, so report honestly: if something is stubbed, uncertain or does not match a published figure, say so.

## Goal

Download, checksum, parse and split the public event logs the project uses, with leakage controls and tests. No model is trained on real data in this task. You prepare data and print statistics only.

## Context

The project tests whether a small transformer trained with a Joint-Embedding Predictive Architecture (JEPA) objective on event logs learns useful representations. Hypothesis H3: a linear probe on the frozen JEPA encoder beats the same transformer trained from scratch on outcome prediction with 1% and 10% of labels. Hypothesis H4: an encoder pretrained on BPI Challenge 2012 still helps when probed on BPI Challenge 2017. The literature review that fixed the choices below is in `literature/topics/t6_process_mining.md`; read its sections 4 and 5 first.

## Where things are

- Repository: `/Users/kapadia/dev/JEPA Multi Agent Orchestration ` (the folder name ends in a space; always quote the path). Python through `uv run`. Existing package: `src/eventjepa/` with `data.py` (canonical frame with columns `case_id`, `activity`, `resource`, `timestamp`, `outcome`; `temporal_split`; prefix extraction). Existing tests: `tests/`. Run `make test` before you start and after you finish.
- Raw data goes in `data/raw/<dataset>/`, processed data in `data/processed/<dataset>/`. Both are git-ignored. Tracked: `data/README.md`, `data/checksums.sha256`, `data/stats/*.json`.

## Files you own

`src/eventjepa/xes.py`, `src/eventjepa/realdata.py`, `scripts/download_data.py`, `scripts/data_stats.py`, `tests/test_xes.py`, `tests/test_realdata.py`, `data/README.md`, `data/checksums.sha256`, `data/stats/eventlogs_*.json`, and the `data` target in the `Makefile`. You may change `src/eventjepa/data.py` and its tests where this brief requires it, and `pyproject.toml` plus `uv.lock` for dependencies. Touch nothing else. Run no git commands that change state. Other agents are working in `literature/`, `testbed/` and `data/raw/traces/` at the same time.

## Datasets

Primary (hypotheses H3 and H4):
- BPI Challenge 2012: https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f (about 3.3 MB)
- BPI Challenge 2017: https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b (about 30 MB)

Robustness (secondary; used only to check that conclusions are not specific to the two loan logs). Find each on 4TU.ResearchData yourself and record the DOI you actually resolved; do not trust a DOI from memory:
- Sepsis Cases event log
- Road Traffic Fine Management Process
- Hospital Billing event log
- BPI Challenge 2015 (the five municipalities) if the outcome labels of the benchmark below can be applied

For each dataset record in `data/README.md`: title, creators, DOI, landing-page URL, licence as stated on the landing page, file names, sizes in bytes, SHA-256, download date. Write the checksums to `data/checksums.sha256`, and make the download script verify them on later runs. If a dataset cannot be downloaded or its licence is unclear, say so and skip it; do not substitute a mirror of unknown origin.

## Reader

Write a small XES reader in `src/eventjepa/xes.py` using only the Python standard library (`xml.etree.ElementTree.iterparse`, with gzip support). Reason: `pm4py` is AGPL v3 and the released code should not depend on it. Keep `pm4py` as a development-only dependency and add a test that the two readers give identical frames (same cases, activities, resources, timestamps, order) on a small XES file and, when the raw files are present, on BPI Challenge 2012 (mark that test to skip when the data is absent).

## Outcome labels

Follow the outcome-oriented benchmark of Teinemaa and colleagues (key `teinemaa2019outcome` in `literature/topics/t6_process_mining.csv`); open the paper and its public preprocessing scripts and follow them, citing the lines you relied on in code comments.
- BPI 2012 and BPI 2017: the label is set by the last offer-state event of the case. Three one-against-rest binary tasks per log: accepted, declined (2012) or refused (2017), cancelled. Cases that do not end in one of the three states are dropped. Report how many.
- Robustness logs: use that benchmark's label definitions where it defines them; otherwise leave the log unlabelled (usable for pretraining only) and say so.
- Compare your case counts and class shares with the benchmark's Table 6 (BPI 2012: 4,685 cases, shares .48/.17/.35; BPI 2017: 31,413 cases, shares .41/.12/.47, as recorded by our reviewer; check these against the paper yourself). Report every difference and explain it if you can. Do not adjust the data to force a match.

## Prefixes and leakage

- A prefix of length k holds the first k events of a case. Every prefix must end strictly before the first event that reveals the label (the label-determining offer event and anything after it). Record the rule precisely, and report how many cases have no usable prefix.
- Case-level attributes that are known at case start may be kept; attributes that are set later must not be.
- All prefixes of a case stay on one side of every split.

## Splits

Implement the strict temporal split of Weytjens and De Weerdt (key `weytjens2021leakage`; open the paper and follow its sections on the split and debiasing):
- order cases by start time; the last 20% form the test set;
- training cases must finish before the test period starts; cases that overlap the boundary are dropped from training (not truncated), and the same rule separates training from validation (validation is the last 20% of the remaining training period);
- apply the paper's correction for bias at both ends of the log, and its removal of extremely long cases, and record the thresholds you derived and how.
The existing `temporal_split` in `data.py` only makes training strict. Extend it or add a new function so that train, validation and test are mutually non-overlapping in time under the strict rule. Record, per log and task, the number of cases and prefixes in each split and how many cases each rule removed.

Label fractions: provide a deterministic function that, given a seed and a fraction (1%, 10%, 100%), returns the labelled subset of training cases, stratified by label, and the same fraction of validation cases for model selection. Model selection must never see more validation labels than the fraction allows.

## Tests (pytest; skip data-dependent tests cleanly when raw files are absent)

- No prefix contains the label-determining event or any later event (checked on every case of the real logs when present, and on a synthetic log always).
- No test case starts before the latest training case ends; same for validation against training, and test against validation.
- No case appears in two splits.
- Vocabularies are fitted on training cases only.
- The labelled subset for a fraction is nested across fractions for a given seed (the 1% subset is inside the 10% subset) and stratified.
- The two XES readers agree.
- Checksums match.
- A label-shuffling test: a logistic regression on simple aggregate prefix features gives AUC within 0.05 of 0.5 when training labels are shuffled. This is a pipeline check, not an experiment; do not report unshuffled model scores anywhere.

## Statistics

`scripts/data_stats.py` writes `data/stats/eventlogs_<dataset>.json` and prints a table per log: cases, events, activities, resources, date range, case length quantiles, case duration quantiles, class shares per task, split sizes, counts removed by each rule. No model scores.

## Makefile

Add a `data` target that runs the download script (idempotent, verifies checksums) and the statistics script.

## Definition of done

`make data` downloads and verifies everything from a clean `data/` folder; `make test` passes with the data present and with it absent.

## Report back (at most 450 words)

Datasets obtained, with sizes, licences and any that failed; case counts and class shares against the published table, with every difference; split sizes and how many cases each rule removed; the exact prefix-cut rule; test count and run time; every deviation from this brief and why; anything you are unsure about.
