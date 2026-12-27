# STATE

Last updated: 2026-12-27.

## Current stage

Stage 0 (setup) and Stage 1 (literature review), running in parallel.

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

## Done

- Repository initialised, layout created, brief saved to `MASTER_PROMPT.md`.
- `literature/protocol.md` version 1.0 fixed before any search.
- Stage 0 engineering: pinned environment (`uv.lock`), `src/eventjepa/`, 38 tests, synthetic smoke test. Manager reran `make test` (38 passed) and `make smoke` (passed). On synthetic data the untuned JEPA probe scores below the random-encoder probe; this is a plumbing check, not a result.
- Free tools installed: Tectonic, elan (Lean), Ollama, Poppler.

## In progress

- Lean prover (brief `briefs/stage11_lean_prover.md`): proofs written, waiting on the Mathlib download to build.
- Stage 1 reviewers: eight topics (see `literature/protocol.md` section 2).

## Next

1. Check each subagent's output (run tests, re-resolve identifiers by script, spot-check full reads).
2. Merge topic files into `literature/matrix.csv`; write `review.md` and `novelty.md`.
3. Stage 1 checkpoint report, then Stage 2 pre-registration.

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
