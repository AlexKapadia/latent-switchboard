# Session start

1. Read `STATE.md`, then continue from "Next".
2. The full brief is `MASTER_PROMPT.md`. Its section 3 rules override everything else.
3. Keep `STATE.md` and `LOG.md` current. Commit small and often. Alex authorised pushing to the public repository `origin` (github.com/AlexKapadia/latent-switchboard) on 2026-12-27: push after each verified piece of work. Never push anywhere else, never force-push.
4. Zero cost is a hard rule: no paid API or service, ever. Local open-weight models only.
5. Work autonomously. Do not stop at checkpoints for approval; write checkpoint reports to `reviews/checkpoints/` and continue.

# Working notes

- The repository folder name ends in a space (`JEPA Multi Agent Orchestration `). Always quote the path.
- Subagents do not run git commands. The manager commits after checking their work.
- Subagents get a self-contained brief (kept in `briefs/`) and own named files only. They run on Opus.
- If a session restart stopped a subagent, check its files and any surviving processes, then resume it with SendMessage to its id; do not start a duplicate.
- Test splits are never touched before the Phase 2 freeze in `PREREGISTRATION.md`. Development runs go to `runs/`, confirmatory results to `results/`.
- No personal names or email addresses in any web request. Use a generic client name.
- Python environment: `uv`, Python 3.11, versions pinned in `uv.lock`. Run things with `uv run`.
- The laptop is shared with Alex's other jobs. One GPU job at a time; check load, swap and memory before starting anything heavy; cap CPU threads in every brief.
- At the very end, delete all downloaded model weights (see `STATE.md` for exactly which). Not before.
