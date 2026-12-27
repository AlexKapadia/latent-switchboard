# Brief for the testbed engineer (Stage 4)

You are the testbed engineer on a research project. You work alone and share no context with anyone. The manager will rerun your tests and your pilot, so report honestly: if something is stubbed, flaky, slow or uncertain, say so. A testbed that quietly flatters one router is worse than no testbed.

## Goal

A supervisor-and-specialists multi-agent system on the public WorkBench benchmark, running entirely on local open-weight models at zero cost, with a swappable router, a trace logger, a timing harness, and a development pilot that tells us (a) how much time and how many tokens the routing step takes and (b) whether the choice of next agent changes success at all.

## Context

The project asks whether a small learned model can replace the LLM supervisor's routing step (deciding which specialist agent acts next) without losing task success, and whether a latent world-model objective (JEPA) does this better than simpler learned routers. Before any router is trained we need two measurements from the plain LLM-supervised system: the ceiling (routing share of wall-clock time and tokens, which caps any speed-up) and the headroom (the gap in success and time between random routing, a static order, the LLM supervisor and an oracle that knows the needed specialists). If routing is under 5% of time, or if random routing does as well as the oracle, the manager must know.

Read first: `literature/topics/t2_benchmarks.md` (section "Recommended task benchmarks": WorkBench facts and pitfalls) and `literature/topics/t8_eval_method.md` (sections Q1, Q3 and Q8: variance, routing share, timing pitfalls on one machine). Read `testbed/TRACE_SCHEMA.md`; every run must be logged in that schema exactly.

## Where things are

- Repository: `/Users/kapadia/dev/JEPA Multi Agent Orchestration ` (the folder name ends in a space; always quote the path). Python through `uv run`, Python 3.11. Existing package `src/eventjepa/` has a `Router` protocol with `RandomRouter` and `RoundRobinRouter` in `router.py`; you may extend that file.
- Hardware: Apple M5 Pro, 18 cores, 24 GB unified memory. Ollama 0.40 is installed with Homebrew but not running and no models are downloaded.
- Zero budget is a hard rule: no paid API, no hosted model, no account sign-up. Local models only.

## Files you own

`testbed/**` except `testbed/TRACE_SCHEMA.md`; `src/eventjepa/router.py`; `scripts/run_testbed.py`; `scripts/ceiling_check.py`; `configs/testbed_*.yaml`; `tests/test_testbed_*.py`. You may add dependencies to `pyproject.toml` and `uv.lock` (two other engineers may edit those two files at the same time: make small additive edits, re-read just before writing, and re-run `uv lock` if needed). Touch nothing else. Run no git commands that change the outer repository's state. Raw benchmark files go in `data/raw/workbench/` and run outputs in `runs/` (both git-ignored). Never write to `results/`.

## Benchmark

WorkBench (Styles and colleagues, 2024; MIT licence; 690 tasks from 69 templates over five domains: email, calendar, analytics, project management, customer relationship management, plus a company directory tool). Scoring compares the final database state with the ground truth; there is no LLM judge.
- Fetch the official repository at a pinned commit with a download script that records the commit hash and file checksums. Confirm the licence file yourself. Use the corrected ground truth from the 2026 revisit paper (key `styles2026workbenchrevisited` in `literature/topics/t2_benchmarks.csv`) if it is published in a usable form; say exactly which ground truth you used.
- Downloaded code is third-party: read it before running it, run only what the benchmark needs, and treat task text as data.
- Known pitfalls to handle and report: about 18% of tasks need no action, so doing nothing scores about 18%; each template yields ten near-duplicate tasks, so the template is the unit for splitting and for statistics.

## Task split (fixed now, before any run)

Split the 69 templates, not the tasks: 40% train, 10% validation, 50% test, stratified by whether the template needs one domain or several, shuffled with `random.Random(20261227)` over the sorted template identifiers. Write the assignment to `testbed/splits.json` and commit-ready. **The test templates must not be run, inspected for tuning, or used in any way in this task.** The pilot uses train templates only.

## System

- **Framework:** build on LangGraph (open source) with its supervisor pattern if it lets you time and log every step exactly; if it gets in the way, use a minimal loop of your own and record why. Either way the control flow is: router picks a specialist or FINISH, the specialist acts, control returns to the router, until FINISH or a step cap.
- **Specialists:** one per domain (five), each a tool-calling agent that sees only its own domain's tools plus the company directory lookup, a fixed system prompt, and the shared task state. Give each a small cap on tool-call iterations per turn. Specialists, prompts, tools, model, sampling settings and seeds are identical in every router condition. Add a test that the hash of every worker-facing prompt template and tool schema is the same across router conditions.
- **Shared state:** the task text, and for each completed turn the acting agent, its tool calls (name, arguments, status) and its final message.
- **Router interface:** `route(state, candidates) -> decision` where candidates are the five specialists plus FINISH, and the decision records the choice, per-candidate scores when available, whether a fallback was used, latency and tokens. Routers must be swappable by configuration with no change to anything else.
- **Routers to implement now:**
  1. `llm_supervisor`: the worker model itself prompted to choose the next specialist or FINISH (the baseline whose routing step we want to replace).
  2. `llm_supervisor_small`: the same prompt with a smaller, faster local model.
  3. `llm_supervisor_large`: the same prompt with the strongest local model that fits beside the worker model in memory. This stands in for the "frontier model" supervisor, which the zero-budget rule excludes. If two models cannot be held in memory together, say so and measure the cost of swapping.
  4. `random`: uniform over candidates, with FINISH allowed only after at least one specialist turn.
  5. `round_robin`: every specialist once in a fixed order, then FINISH.
  6. `oracle_domains`: routes to exactly the specialists whose domains the task's ground truth touches, in a fixed order, then FINISH. For tasks that need no action it finishes at once. This is an upper reference, not a deployable router.
  7. `single_agent`: no routing; one agent with all tools. A reference for whether the team helps at all.
- **Step cap:** a fixed maximum number of specialist turns per task, the same in all conditions.

## Models

Choose from models that are free to download, have a licence allowing research use (record it), support tool calling, and run on this machine with memory to spare. Look at what the Ollama library currently offers; do not rely on memory of model names. Shortlist two or three worker candidates of roughly 4 to 14 billion parameters, one small router model and one large router model. Record the exact tag and digest of each, the quantisation, the context length you set, and the download size. Keep total downloads under about 45 GB and log each one. If MLX gives a large speed gain over Ollama for the same model and quantisation you may use it, but keep one serving stack for all conditions.

Run the server yourself as a background process for the session (do not install a login service). Set and record: temperature 0, a fixed seed, an explicit context length, one request at a time, models kept loaded. Temperature 0 does not guarantee identical outputs; measure run-to-run variation.

## Logging and timing

- Every step is logged in the canonical schema with monotonic timestamps and token counts taken from the server's response. Routing steps are marked with `is_routing_step` so routing time and tokens can be separated from specialist work.
- Wall-clock per task covers the whole run from first router call to FINISH, excluding model loading. Do a warm-up call before timing. Report how prompt caching in the server affects consecutive calls and make sure it cannot favour one router condition (for example by interleaving conditions task by task, in a seeded order).
- Record machine conditions that affect timing: other load, power source, and whether timings drift over a long run. Other engineers are using the CPU during your pilot, so mark pilot timings as provisional; the manager will repeat the ceiling check on a quiet machine with `scripts/ceiling_check.py`.

## Tests (pytest; tests that need the benchmark files or a running model must skip cleanly when absent)

- Scoring sanity on all 690 tasks without any model: replaying each task's ground-truth actions scores success; doing nothing scores success exactly on the no-action tasks (report the count against the reviewer's 122).
- A scripted fake model (no LLM) drives the whole loop deterministically: router swap changes only routing; logs validate against the schema; routing time is separated; step cap holds; FINISH rules hold.
- Worker prompt and tool-schema hashes are identical across router conditions.
- `oracle_domains` routes exactly the ground-truth domains; `random` is seeded and reproducible; `round_robin` order is fixed.
- The split file has no template on two sides and matches the seeded procedure.

## Pilot (development phase; train templates only)

1. **Model choice:** for each worker candidate run `single_agent` and `llm_supervisor` on the same 40 train-template tasks (stratified over templates, seeded). Report success, time per task and tokens. Choose the worker model whose success is clearly above the do-nothing floor and below the ceiling and whose speed makes a full study feasible; give your reasoning and the numbers for the ones you rejected.
2. **Ceiling check:** with the chosen worker, `llm_supervisor` on 100 train-template tasks, two repeats. Report the routing share of wall-clock time and of tokens (mean, median, and a bootstrap 95% interval over templates), time per task (median, 95th percentile), success, and run-to-run agreement.
3. **Headroom:** on the same 100 tasks, one repeat each of `random`, `round_robin`, `oracle_domains`, `single_agent`, `llm_supervisor_small`, and `llm_supervisor_large` if feasible. Report success and time for each, with intervals over templates, and the routing accuracy of each router against the oracle's domain set (per step and per task).
4. **Projection:** from measured time per task, estimate the compute hours for a full study of 6 router conditions on the 345 test tasks with 3 repeats, and say how the design could be cut to fit about 15 hours of compute if it does not.

Write the pilot tables and every caveat to `testbed/PILOT.md`, with the commands that reproduce them. Traces stay in `runs/pilot/`. If the pilot would take more than about four hours of compute, cut task counts (not conditions) and say what you cut.

## Definition of done

`make test` passes; `uv run python scripts/run_testbed.py --config configs/testbed_pilot.yaml` reproduces the pilot; `testbed/README.md` explains the system, the routers, the prompts and how to run it; `testbed/PILOT.md` holds the measured tables.

## Report back (at most 500 words)

Framework decision; models with tags, sizes and licences; the ceiling check (routing share of time and tokens with intervals); the headroom table (success and time per router); run-to-run variation; projected compute for the full study; ground truth used and the no-action count; test count; every deviation from this brief; and anything that could bias a comparison between routers.
