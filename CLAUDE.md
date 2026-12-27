# Session start

1. Read `STATE.md`, then continue from "Next".
2. The full brief is `MASTER_PROMPT.md`. Its section 3 rules override everything else.
3. Keep `STATE.md` and `LOG.md` current. Commit small and often. Never `git push` without Alex's explicit go-ahead.

# Working notes

- The repository folder name ends in a space (`JEPA Multi Agent Orchestration `). Always quote the path.
- Subagents do not run git commands. The manager commits after checking their work.
- Subagents get a self-contained brief and own named files only.
- No personal names or email addresses in any web request. Use a generic client name.
- Python environment: `uv`, Python 3.11, versions pinned in `uv.lock`. Run things with `uv run`.
