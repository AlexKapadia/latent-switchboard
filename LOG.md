# LOG

Dated lab notebook. Newest entry last. Commit hashes are added after each commit.

## 2026-12-27

- Session 1 started. Repository folder was empty: the prototype `jepa_eventlog.py` named in the brief is absent and a search of the machine did not find it. Decision: rebuild it from the brief's description in Stage 0 and flag this to Alex.
- Machine: Apple M5 Pro, 18 cores, 24 GB memory. Present: Python 3.11, uv 0.13, git, make. Missing: Lean, LaTeX, Ollama.
- `git init`, layout created, brief saved verbatim as `MASTER_PROMPT.md`.
- `literature/protocol.md` v1.0 written before any search was run.
- Alex instructed full autonomy. Interpretation recorded in `STATE.md`.
- Launched the Stage 0 engineer and eight Stage 1 literature reviewers (Opus).
- Commits 9565bdf (brief, living files, protocol, briefs) and bc599ce (identifier re-verification script). Public repository created: https://github.com/AlexKapadia/latent-switchboard.
- Alex: zero cost at every stage; public repository and pushes authorised. Recorded in `STATE.md`.
- Installed free tools with Homebrew: Tectonic 0.17.0 (LaTeX), elan-init 4.5.0 (Lean), Ollama 0.40 (local models), Poppler (PDF text). No model weights downloaded yet.
- `scripts/verify_matrix.py` tested on four sample rows. The DOI path works. The arXiv path returned HTTP 429 (rate limit) because eight reviewers are using the API at once; the script now reports FETCH_FAILED separately from NOT_FOUND. Re-test when the reviewers finish.
- Launched the Lean prover early (brief: `briefs/stage11_lean_prover.md`). The lemmas are fixed by the brief and do not depend on the literature review.
- Stage 0 engineer finished. Manager reran `make test` (38 passed) and `make smoke` (passed). Commit 33bb80c. Open design issues recorded in `STATE.md`.
- Lean prover finished: 22 theorems for the 7 statements, Lean v4.37.1, Mathlib tag v4.37.1 (commit 58f6e1ab). Manager reran `bash lean/check.sh` (exit 0; every theorem depends only on propext, Classical.choice, Quot.sound) and read the AUC file. `make lean` wired. Download on disk: about 7.7 GB in `lean/.lake`, 3.3 GB in `~/.elan`. Scope limits to respect in the paper are in `lean/STATEMENTS.md` (Statement 1 uses one encoder for input and target; no EMA target is modelled).
- Alex: the work must be publishable; Claude's role must be stated honestly; follow what others do on AI authorship. Researcher launched to check venue policies and precedents.
- All eight Stage 1 reviewers finished. Raw totals: 525 rows; 469 unique items screened and 193 marked `full` before the manager's de-duplication and checks (targets: 150 and 50). Every seed arXiv ID in the brief resolved to the stated title according to the reviewers. Seed corrections: "LangChain Switchyard" is NVIDIA NeMo Switchyard and routes models; one seed author is "Gavrilov", not "Garvilov". arXiv keyword search was rate-limited (HTTP 429) for all reviewers, so a gap-filling pass is needed before `novelty.md` is final.
- Reviewer t2 reported running `pkill -f ax.py`, which could have stopped another reviewer's script of the same name. No reviewer reported an unexplained stop.
- AI-authorship researcher finished (`literature/ai_authorship.md`). Decision: Alex is sole author; Claude is named on the title page, in the abstract and in a full contribution statement; commits carry a Claude co-author line. Reason: arXiv, NeurIPS, ICML, ACL and ICMJE bar AI authors, and the closest precedent (arXiv 2601.02484) uses this form. Nature, Science and COPE pages could not be opened and need a manual check.
- Manager's identifier re-verification of all eight files started (442 arXiv IDs, 20 DOIs).
- Manager's identifier check finished: 518 of 518 rows with an arXiv ID or DOI match the registry on title, first author and year (`literature/verification_report.csv`). The script was confirmed to flag a deliberately wrong title. `literature/matrix.csv` built: 469 unique records, 193 read in full, 17 excluded.
- Independent spot-check of 40 extracted claims (20 design-critical, 20 random, seed 20261227): 33 confirmed, 5 minor, 2 wrong, 0 unsupported. No headline number was wrong; errors were in interpretation. Corrections in `literature/corrections.csv`. One error (which ends of the log the strict split debiases) had reached the pre-registration draft and the data brief; both corrected before commit, and the data engineer was told.
- `PREREGISTRATION.md` Phase 1 committed at 2026-12-27T16:48Z (commit 843000d), before any model was trained on real data and before any pilot result was reported. Phase 2 (margins, frozen configurations) follows the ceiling check.
- Launched: gap-filling reviewer (arXiv keyword searches now that the rate limit has cleared), data engineer A (event logs), data engineer B (agent traces), testbed engineer (WorkBench, local models, pilot on training templates).
