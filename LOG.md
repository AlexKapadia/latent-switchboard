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
