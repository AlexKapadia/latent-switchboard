# STATE

Last updated: 2026-12-27.

## Current stage

Stage 0 (setup) and Stage 1 (literature review), running in parallel.

## Standing instructions from Alex

- 2026-12-27: "you are going to do this autonomously with no help from me." Interpretation: do not stop at CHECKPOINTs to wait for approval. Write each checkpoint report to `reviews/checkpoints/` and continue.
- 2026-12-27: nothing may ever cost money. No paid API, no paid service, at any stage. Everything runs on free tools and local open-weight models. Consequence: the "LLM supervisor with a frontier model" baseline in the brief cannot be run through a paid API. It is replaced by the strongest open-weight model that runs on this laptop, and the change is recorded in `PREREGISTRATION.md` and in the paper's limitations.
- 2026-12-27: Alex authorised creating a new public GitHub repository and pushing to it. Repository: `latent-switchboard` under Alex's account. Push after each verified stage. Commits use the GitHub no-reply address so no personal email is published.
- Large free downloads (Lean and Mathlib, LaTeX, local model weights, datasets) are covered by the autonomy instruction. Log each one with its size in `LOG.md`.

## Done

- Repository initialised, layout created, brief saved to `MASTER_PROMPT.md`.
- `literature/protocol.md` version 1.0 fixed before any search.

## In progress

- Stage 0 engineer: environment, package skeleton, synthetic smoke test, Makefile, tests.
- Stage 1 reviewers: eight topics (see `literature/protocol.md` section 2).

## Next

1. Check each subagent's output (run tests, re-resolve identifiers by script, spot-check full reads).
2. Merge topic files into `literature/matrix.csv`; write `review.md` and `novelty.md`.
3. Stage 1 checkpoint report, then Stage 2 pre-registration.

## Open questions and known issues

- The prototype `jepa_eventlog.py` named in the brief is not in the repository and was not found on this machine. The Stage 0 engineer is rebuilding it from the description in the brief. If the original turns up, compare it with `src/eventjepa/`.
- Not installed on this machine: Lean 4 (elan), LaTeX, Ollama. Needed for Stages 4, 11 and 13.
- Hardware: Apple M5 Pro, 18 cores, 24 GB memory, about 470 GB free disk.
