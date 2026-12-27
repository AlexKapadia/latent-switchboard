# Testbed: supervisor and specialists on WorkBench, local models only

A task goes to a router, which picks one of five specialists or `FINISH`. The specialist works with its
own tools and hands control back. This repeats until `FINISH` or the cap of 6 specialist turns. Only the
router differs between conditions. Results and caveats are in `PILOT.md`.

## Run it

```bash
uv run python testbed/fetch_workbench.py                 # benchmark at a pinned commit, checksums verified
ollama pull qwen3.5:9b-q4_K_M                            # models: see configs/testbed_pilot.yaml
sh testbed/serve.sh > runs/ollama_server.log 2>&1 &      # session-only server on localhost
uv run python scripts/run_testbed.py --config configs/testbed_pilot.yaml     # the pilot, resumable
uv run python scripts/run_testbed.py --config configs/testbed_pilot.yaml --report-only
uv run python scripts/ceiling_check.py                   # routing share only, fresh folder each time
uv run pytest -q tests/test_testbed_*.py                 # needs no model
```

The pilot config skips runs already in `runs/pilot/`. For a fresh copy add `--out runs/pilot_rerun`.
Use `testbed/serve.sh`, not a plain `ollama serve`: it switches off a cache that would leak between runs.

## Files

| File | Role |
|---|---|
| `fetch_workbench.py`, `workbench_checksums.json` | Pinned download and checksums |
| `workbench.py` | Tasks, tools, sandbox state and WorkBench's own scorer |
| `make_splits.py`, `splits.json` | Fixed split of the 69 templates: 27 train, 7 validation, 35 test |
| `prompts.py` | Every prompt |
| `system.py` | The LangGraph loop, specialists and logging |
| `llm.py`, `serve.sh` | Local model client and server settings |
| `runner.py`, `analysis.py`, `report.py`, `schema.py` | Run order, statistics, tables, log validation |
| `../src/eventjepa/router.py` | Router interface and routers |

## Framework

LangGraph 1.3.6, as a two-node `StateGraph`: `router` and `specialist`, with conditional edges. Its
prebuilt supervisor was not used, because there the supervisor must be a tool-calling LLM and cannot be
swapped for a rule or a classifier. Both nodes time and log themselves, so timings do not depend on
LangGraph internals.

## Specialists

Order: analytics, calendar, customer records, project management, email. Email is last because it is
usually the reporting step; `round_robin` and `oracle_domains` share this order. Each specialist has the
tools of its domain and the company directory, one fixed system prompt, and a user message with the task
and the shared state. The shared state holds, for each finished turn, the agent, its tool calls (name,
arguments, status) and its final message. Raw tool results are not shared, so a fact reaches a teammate only
through the message. A turn has at most 8 model calls. `single_agent` has all tools and at most 20 calls.

The prompts tell agents to act without asking for confirmation, since nobody can answer. Tool schemas and
the date sentence are WorkBench's own, with `.` replaced by `__` in tool names.

## Routers

`route(state, candidates) -> Decision`. A `Decision` holds the choice, scores when available, the fallback
flag, latency and tokens. Routers see the task text and the shared state only.

| Condition | Rule |
|---|---|
| `llm_supervisor` | The worker model names the next specialist or `FINISH` |
| `llm_supervisor_small`, `llm_supervisor_large` | Same prompt, other local model |
| `random` | Uniform; `FINISH` allowed only after one turn. Seeded per task and repeat |
| `round_robin` | Every specialist once, then `FINISH` |
| `oracle_domains` | The task's declared domains, then `FINISH`; `FINISH` at once if no action is needed |
| `single_agent` | No routing, one agent with all tools |

The LLM supervisor answers with `{"next": "<name>"}`, constrained to the candidate names, without written
reasoning. This is close to the cheapest possible LLM supervisor; one that reasons first would take longer.

**What the oracle knows.** "Declared domains" is WorkBench's `domains` label, which includes domains that are
only read. The oracle also knows whether the task needs any action, which no real router can know before the
condition has been checked. On those tasks it scores 100% by doing nothing. Compare routers on "success,
action needed" as well as overall.

To add a router, write a class with `route`, and add a branch to `System.make_router`.

## Logs

Each phase folder has `steps.jsonl` and `runs.jsonl` in the schema of `TRACE_SCHEMA.md`, plus:

- `details.jsonl`: route, executed calls, errors, and per model call the prefill time, decode time and cached
  tokens. It also holds the oracle set, so never use it as router input.
- `manifest.jsonl`: models with digests, options, prompt hashes, versions and machine state.

The router's choice is in `selected` on routing steps (also in `content`). When one model response holds
several tool calls, the first step carries its time and tokens and the others only their own tool time.
`tokens_in` counts the whole prompt, cached or not.

## Serving and timing

- One stack for everything: Ollama with GGUF `q4_K_M` builds and explicit tags. Default tags pick another
  build on a Mac.
- Temperature 0, seed 0, 16,384 tokens of context, one request at a time, thinking off. The penalties that
  model packages set (`presence_penalty 1.5` for Qwen) are neutralised, and draft models are off.
- An overlong prompt raises an error and fails the run. It is never cut silently.
- Every run starts with a cold prompt cache: the server's cross-request cache is off, and a short unrelated
  request overwrites each model's live slot before the clock starts. Reuse inside a run is kept.
- Conditions are interleaved in a seeded, balanced order (`runner.py`).
- Wall-clock covers first router call to `FINISH`. Loading, warm-up, cache flush and scoring are outside it.

## Scoring

WorkBench's evaluator replays the executed calls and compares final database states with the corrected 2026
ground truth (v2). One difference from its own runner: calls that never reached a tool (unknown tool or
argument name) return an error to the agent and are left out of the replay, where WorkBench would fail the
task. A run with a server or context error counts as failed.
