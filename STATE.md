# STATE

Last updated: 2026-12-27.

## Current stage

Stage 1 (closing), Stage 3 (data) and Stage 4 (testbed pilot), running in parallel. Pre-registration Phase 1 is committed.

## Standing instructions from Alex

- 2026-12-27: "you are going to do this autonomously with no help from me." Interpretation: do not stop at CHECKPOINTs to wait for approval. Write each checkpoint report to `reviews/checkpoints/` and continue.
- 2026-12-27: nothing may ever cost money. No paid API, no paid service, at any stage. Everything runs on free tools and local open-weight models. Consequence: the "LLM supervisor with a frontier model" baseline in the brief cannot be run through a paid API. It is replaced by the strongest open-weight model that runs on this laptop, and the change is recorded in `PREREGISTRATION.md` and in the paper's limitations.
- 2026-12-27: Alex authorised creating a new public GitHub repository and pushing to it. Repository: `latent-switchboard` under Alex's account. Push after each verified stage. Commits use the GitHub no-reply address so no personal email is published.
- Large free downloads (Lean and Mathlib, LaTeX, local model weights, datasets) are covered by the autonomy instruction. Log each one with its size in `LOG.md`.

- 2026-12-27: "make sure you actually test with good real data" and "nothing crappy". Synthetic data is for plumbing checks only. Every claim rests on established public datasets and benchmarks, each vetted for licence, label quality and known flaws before use.
- 2026-12-27: the final `README.md` must be polished, with the paper's figures embedded, when the work is released.
- 2026-12-27: "this MUST be publishable at the end." Held as a quality bar, not a promise of acceptance and not a reason to favour a positive result.
- 2026-12-27: "in the authors make sure Claude is included; I do not want to lie to people." Intent: full honesty about AI involvement. Plan: (a) the repository README and CITATION file name Claude (Anthropic) as the AI system that carried out most of the work under Alex's direction; (b) the paper carries a prominent title-page note and a detailed "Author contributions and use of AI tools" statement saying exactly what Claude did; (c) before the paper stage, the reference checker confirms the current authorship policies of arXiv and the target venues. To my knowledge these do not allow an AI system as a named author, which would conflict with "publishable"; if that is confirmed, Claude appears in the note and statement, not the formal author list, and the point goes into `reviews/needs_human.md` for Alex to decide.
- 2026-12-27: "the whole point is you research and try and make a framework that works." The aim is the best working framework we can build, informed by where published attempts failed. Method: a development phase on development data to make it work, then a frozen confirmatory test on held-out tasks. Honest reporting still applies.
- 2026-12-27: "do all of our own experiments also and there are other datasets you can try with." Every reported number comes from our own runs. Use more datasets than the brief names; the pre-registration separates primary datasets (per hypothesis) from robustness datasets.
- 2026-12-27: Alex named his inspiration: "The Economics of Intelligence" (Imas, Koh and Legg, Google DeepMind, 2026; he recalled it as "Automating Intelligence") and its "supercooperative AI" regime. He wants it used as background and motivation ("to help get to super coordination"). Topic `t10_econ_coordination` added to the review. The paper's Introduction uses it as motivation, with claims limited to what our study actually tests (the routing step of one supervisor system).
- 2026-12-27: Alex judged the test data "nowhere near enough". Standing rule from now on: test on large, established data for every hypothesis. Done so far: `PREREGISTRATION.md` 12.3 (extended event-log evaluation with more logs and two label-rich tasks, fixed before any test result); a data engineer is obtaining the extra logs; a scout is vetting a second task benchmark and larger public trace sets.
- 2026-12-27: Alex fixed the primary worker model as the 9-billion-parameter model (`qwen3.5:9b-q4_K_M`), then said to test with all three sizes: 9B (headline), 4B and 2B as a pre-specified robustness axis (`PREREGISTRATION.md` 12.3). The pilot's smaller-worker phases are reinstated.
- 2026-12-27: Alex: model runs must not interfere with other agents' work on this laptop (ours, and his own other jobs, which also run here). His other jobs are never to be slowed, paused or asked about: this project waits for the right moment instead (a phase that needs more memory than is free waits and retries; phases that fit run first). Rules: one GPU job at a time; CPU jobs capped and staggered (check `uptime`, swap and memory before launching anything heavy; do not launch a new heavy job while load is above about 12 or swap is nearly full); at most two models resident in Ollama.
- 2026-12-27: Alex: when the project is completely finished with all models, delete every downloaded model weight from disk. This is authorised in advance for: everything under `~/.ollama/models` (all of it was downloaded by this project: qwen3.5, gemma4, ministral-3, all-minilm; about 35 GB) and the `sentence-transformers/all-MiniLM-L6-v2` files in `~/.cache/huggingface`. Do it only at the very end (after the final audit and any reviewer-requested reruns), list what was deleted in `LOG.md`, and keep tags and digests in the paper so the models can be downloaded again. Do not delete anything else.

## Done

- Stage 0: repository, pinned environment, `src/eventjepa/`, 38 tests, synthetic smoke test (manager reran both).
- Stage 11 (early): Lean proofs of seven statements, `make lean` passes (manager reran).
- Stage 1, mostly: eight topic reviews; 469 unique records, 193 read in full; all 518 identifiers re-verified by script; independent spot-check of 40 claims (2 interpretive errors, corrected in `literature/corrections.csv`); AI-authorship findings (`literature/ai_authorship.md`).
- Stage 1 closed: `literature/review.md`, `literature/novelty.md`, gap-fill pass, `reviews/checkpoints/stage1.md`. Matrix: 514 unique records, 204 read in full.
- Stage 2, Phase 1: `PREREGISTRATION.md` committed (843000d).
- Stage 3A: event logs (BPI 2012, BPI 2017, Sepsis, Traffic Fines) obtained, verified against 4TU's published checksums, labelled and split; counts match the published tables. Deviations 8 to 10 recorded. `results/TEST_ACCESS.md` started.
- Literature topic t10 (economics of coordination): matrix now 549 records, 212 read in full.
- Agent-side data vetted (`literature/data_scout_agents.md`); additions fixed in `PREREGISTRATION.md` 12.3 (BFCL multi-turn as second live benchmark; published WorkBench runs for H2; Nebius OpenHands trajectories, 67,074 runs, for H5).
- Stage 3C: ten more event logs verified; next-activity and remaining-time tasks on all logs (`src/eventjepa/realdata_ext.py`, `data/README_extended.md`). Nine logs and 23 cells enter the extended H3 verdict (`PREREGISTRATION.md` 12.3).
- Stage 12 (first part): `paper/refs.bib` (151 entries), `make refs` passes; four OpenReview records need a human (`reviews/needs_human.md`).
- H5 development study on MAADBench (development rooms only): JEPA within-task AUROC 0.615, below the simpler learned comparator (0.673) and not clearly above text length; much of the signal comes from timed-out runs. `reports/dev_monitor.md`. A second development round is planned once the larger trace set is on disk.
- Stage 3E: SWE-rebench OpenHands trajectories (67,074 runs), the WorkBench authors' published runs and BFCL multi-turn data are on disk, split and described (`data/TRACES_EXTENDED.md`).
- Stage 9 code: `src/eventjepa/stats.py` and `scripts/aggregate.py` implement the section 9 decision rules (70 tests), written before any confirmatory result; readings fixed in `PREREGISTRATION.md` 12.2.
- Stage 3B: public agent traces downloaded, pinned, converted (manager reran 35 tests and the statistics).
- Free tools installed: Tectonic, elan (Lean), Ollama, Poppler.

## PAUSED on 2026-12-27 at about 21:00 CET, at Alex's request ("we will continue this another day")

Nothing of this project is running: no subagent, no background process, and the Ollama server is stopped. Models are still on disk (about 35 GB in `~/.ollama`); they are deleted only at the very end.

**To resume, in this order** (check `uptime`, memory and swap first; the laptop is shared):

1. Read the three pause notes, copied into git at `reviews/checkpoints/paused_2026-12-27/` (originals in `runs/`, which is not in git): `pilot_PAUSED.md`, `eventlog_PAUSED.md`, `monitor_PAUSED.md`. Each gives exact resume commands.
2. **Testbed pilot** (agent id `a2eb99f3d90b0fbbc`, brief `briefs/stage4_testbed.md`): start the Ollama server (`sh testbed/serve.sh > runs/ollama_server.log 2>&1 &`), then resume. Done: three model-choice phases; block A at 162 of 324 runs. Still to do: rest of block A; block B (needs about 16 GB free; waits for room); the 4B and 2B worker phases (four arms each, 27 tasks); the ceiling check; the projection; `testbed/PILOT.md`. Then the manager reruns the ceiling check on a quiet machine and completes `PREREGISTRATION.md` section 12.
3. **Event-log experiments** (agent id `ac290b2b837888f93`, brief `briefs/stage6_eventlog_experiments.md`): 34 of 432 search runs done; resuming skips finished runs. **First install the staged runner** from `runs/dev_eventlog/staged/` (copy in git under `reviews/checkpoints/paused_2026-12-27/eventlog_staged/`). Then: search, reproduction check of three runs, selection, five seeds, stopping-rule diagnostics (JEPA, all four controls, other pretraining arms), tables, `reports/dev_eventlog.md`. After that, a follow-up task: the nine extended logs and the next-activity and remaining-time tasks (`PREREGISTRATION.md` 12.3).
4. **H5 diagnosis** (agent id `a4724afa2cb66422d`): steps 1 and 2 done (no bug found; longer training does not close the gap: JEPA 0.616 to 0.631 from 10 to 200 epochs, comparator 0.684 at 50); step 3 partial; steps 4 to 6 not started (target space, amount of data, search). Then `reports/dev_monitor_diagnosis.md`. After that: the same study on the SWE-rebench OpenHands trajectories (H5-SWE).
5. Resume each engineer with SendMessage to its id (do not start duplicates). If an id no longer resolves, start a fresh Opus subagent with the same brief plus the pause note.

**Uncommitted-then-committed work in progress:** the testbed code and the event-log experiment code were committed at the pause as work in progress. They have NOT been verified by the manager (no rerun of `make test` after the last edits). Verify before relying on them.

## Next

1. Check each engineer's work when it reports (rerun tests, inspect outputs). Repeat the ceiling check on a quiet machine with `scripts/ceiling_check.py`.
2. Complete `PREREGISTRATION.md` Phase 2 (section 12) from the ceiling and headroom checks: models, H1 time margin M, repeats, H5 prefix length (at most 4 on MAADBench), embedding model. Commit before any router is trained.
3. Development phase: event-log experiments (H3, H4) on training and validation data; router training data collection on training templates (LLM-supervised and exploratory runs); JEPA router and all comparators.
4. Freeze configurations in `configs/final/`, record hashes in section 12, then the confirmatory runs on test splits.
5. Stages 8 to 15: ablations, statistics, figures, references, paper, simulated review, audit. Final README with figures.
6. Authorship: Alex sole author; Claude named on the title page, in the abstract and in the contribution statement.
7. Needs a human: read ReLay (ICLR 2027 submission) and the 2022 Hasselt thesis; see `reviews/checkpoints/stage1.md`.

## Open questions and known issues

- The prototype `jepa_eventlog.py` named in the brief is not in the repository and was not found on this machine. The Stage 0 engineer is rebuilding it from the description in the brief. If the original turns up, compare it with `src/eventjepa/`.
- Carry into Stage 2 and Stage 3 (raised by the Stage 0 engineer, not yet fixed):
  - Model selection currently uses all validation labels even in the low-label settings. The pre-registration must restrict selection to the labelled fraction.
  - Strict split mode drops only training cases that run past the split time. Validation cases can still overlap the test period.
  - Cases shorter than the prefix length are excluded; a case of exactly the prefix length is complete, so its outcome may be trivially visible. Decide the prefix rule in the pre-registration.
  - The collapse flag checks only the mean embedding standard deviation.
  - `pm4py` is AGPL v3. Plan: a small standard-library XES reader as the default, cross-checked against pm4py in a test, so the released code does not depend on an AGPL library.
  - LightGBM was dropped (needs `libomp`); gradient-boosted trees use scikit-learn's `HistGradientBoostingClassifier`.
- Hardware: Apple M5 Pro, 18 cores, 24 GB memory, about 470 GB free disk.
