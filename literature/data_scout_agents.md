# Dataset scout: larger data for the agent-side hypotheses

Date: 2026-12-27. Scope: H1 and H2 (live routing), H5 (failure monitoring), H2 offline. New sources are in `literature/topics/t11_data_scout.csv`; sources already reviewed keep their keys from the t1, t2 and t7 files.

**How to read the numbers.** "Our count" means computed for this note from the public files at the pinned revision (outcome columns read remotely, or task files parsed as text). Everything else is quoted from the named page. No benchmark was installed or run, so every time estimate is a calculation, not a measurement.

**Terms.** A *mixed task* has at least one failed and one successful run. A *cell* is one task under one agent configuration. A *within-cell pair* is a failed and a successful run from the same cell.

## Summary

| Part | First choice | Second | Third |
|---|---|---|---|
| A. Live routing | BFCL multi-turn (200 independent conversations) | AutomationBench `simple` domain (200 tasks, 14 apps) | AppWorld (250 scenarios), only if a pilot shows it is off the floor |
| B. Runs with outcomes | Nebius SWE-rebench OpenHands (1,741 mixed tasks) | Nebius SWE-rebench leaderboard (1,769 mixed cells on 200 tasks) | Exgentic Traces v2, without BrowseCompPlus (about 406 mixed tasks) |
| C. Offline routing | WorkBench published runs (8,160 runs on our development templates) | BFCL-Result logs (109 model configurations) | Exgentic AppWorld runs (2,000) |

Two limits hold across the note:

1. **No multi-agent set met every requirement of part B.** All three part B choices are single-agent runs, where the "actor" at each step is a tool. They can test whether prediction error flags failing runs. They cannot test whether it flags bad hand-offs.
2. **No set in part C logs an orchestrator choosing between agents, with a clear licence and a known right answer.** The choices listed log a single agent choosing between tool domains. That is a proxy for routing.

## A. Task benchmarks for live routing

**Obstacle common to many candidates:** the laptop has no Docker, Colima, Podman or OrbStack installed (checked with `which` and `/Applications`). A free container runtime would be extra software sharing 24 GB with the model.

| Benchmark | Tasks | Domains or apps | Families | Scoring | Licence | Install and user simulator | Verdict |
|---|---|---|---|---|---|---|---|
| **BFCL multi-turn** (`patil2025bfcl`) | 800 = 4 variants of the same 200 conversations | 8 tool classes | 200 conversations; 195 distinct starting states (our count) | Final state and response checks | Apache-2.0 (repository) | Python only; scripted user turns, no simulator | **Usable with stated work** |
| **AutomationBench `simple`** (`shepard2026automationbench`) | 200 | 14 apps written to (our count) | 200 individually named tasks; 49 distinct combinations of apps and check types is a cautious family count (our count) | End-state assertions, no judge | MIT | Python 3.13 or later; no simulator | **Usable with stated work** |
| AutomationBench scored tasks, release 1.0.6 | 600 | 6 business domains, 47 simulated tools (README) | Individually named tasks | As above | MIT | As above | Not usable as main test: likely floor. Haiku 4.5 passes 1.5% of the (harder) scored set (paper); best public-set score is 50.3% (README) |
| **AppWorld** (`trivedi2024appworld`) | 750 | 9 apps, 457 APIs (README) | 250 scenarios, 3 tasks each (paper, section on the benchmark) | State-based unit tests | Apache-2.0; part of the code must be redistributed encrypted | `pip`, works without Docker (README); no simulator | Usable only after a pilot: Qwen3-8B completes 5.4% at full precision and 3.0% at 4-bit (`mcclendon2026scaffolding`, Table 3) |
| OfficeBench (`wang2024officebench`) | 300 | Office apps; 93 single-app, 95 two-app, 112 three-app | 167 task directories (our count) | Exact, fuzzy and execution checks | Apache-2.0 | Docker | Not now: Docker, and Llama 3 70B passes 27.33% (README) |
| EnterpriseOps-Gym (`malay2026enterpriseopsgym`) | 1,150 | 8 domains, 512 tools | Not stated | SQL checks of final state | Apache-2.0 | One Docker image per domain | Not now: Docker; best model 34.1% (README) |
| Toolathlon-GYM (derived from `li2025toolathlon`) | 503 | 25 MCP servers | Not stated | Per-task check script | Apache-2.0 | Docker and PostgreSQL, one container per task | Not now: Docker; small-model success unknown |
| Tool Decathlon (`li2025toolathlon`) | Not re-counted | Real applications | Not stated | Per-task check script | MIT | Accounts, tokens and internet access (README) | Fails: needs accounts and live services |
| Agent-Diff (`pysklo2026agentdiff`) | 224 | 4 services | Not stated | State difference | MIT | Self-hosting uses docker-compose; agent writes code | Not now: Docker, only 4 services |
| MCPMark (`wu2025mcpmark`) | 127 | Several MCP services, one per task | Not stated | Check script per task | Apache-2.0 | Service set-up, some with accounts | Fails: each task names one service, so there is no routing decision |
| tau-bench, tau2-bench (`yao2024taubench`, `barres2025tau2bench`) | tau: 115 retail, 50 airline | One domain per conversation | Not stated | Database state; tau2 also has checks scored by a judge | MIT | Needs an LLM user simulator. A local model could play it, but its errors would add noise to the outcome | Fails: simulator, and the domain is fixed per task |
| ToolSandbox (`lu2024toolsandbox`) | 1,032 | Phone-style tools | Not stated | Milestones | Apple's own licence text; GitHub reports no standard licence | GPT-4o plays the user | Fails: simulator is a paid model |
| ACEBench (`chen2025acebench`) | 1,023 per model in the AgentSuite logs | Mixed | Not stated | Mostly programmatic | MIT | Agent part has multi-turn interaction with a user | Not pursued: simulator in the relevant part |
| MultiAgentBench / MARBLE (`zhu2025multiagentbench`) | Not re-counted | Games, coding, research, database | Not stated | Uses a judge model (`--eval_model`, README) | MIT | Docker for the database scenario, a Minecraft server for another | Fails: LLM judge |
| TheAgentCompany (`xu2024theagentcompany`) | Not re-counted | Self-hosted company services | Not stated | Task checkers | MIT | Docker, 30+ GB disk (README) | Fails: too heavy for the laptop alongside a model |
| AgentBench (`liu2023agentbench`) | Not re-counted | 8 separate environments (abstract) | Not stated | Programmatic | Apache-2.0 | Docker Compose | Fails: environment is fixed per task |
| VAKRA (`naik2026vakra`) | Not re-counted | 62 domains, over 8,000 APIs | Not stated | Replays tool calls | CC BY-NC-SA 4.0 | Docker; 39 GB dataset; test split gated | Fails: size, gate, non-commercial terms |
| Gaia2 (`froger2025gaia2`) | 800 scenarios | Phone-style apps, 10 universes | Not stated | Documentation describes a "judge system" | Code MIT, data CC BY 4.0 | Python | Fails the no-judge rule as documented. How much of the judge is rule-based was not checked |
| ToolHop (`ye2025toolhop`) | 995 | 3,912 tools tied to queries | Queries | Exact answer | Code Apache-2.0, data CC BY 4.0 | Python | Fails: no shared domains, so no specialist to choose |
| TaskBench (`shen2023taskbench`) | 28,271 before filtering | 3 | Not stated | Compares tool graphs | MIT | Python | Fails: nothing is executed |
| m&m's (`ma2024mnms`) | 4K+; 1,565 human-verified | 33 tools | Not stated | Plan comparison | No licence detected | Several outside API keys (README) | Fails: licence and outside services |
| NESTFUL (`basu2024nestful`) | Over 1,800 | Mathematics and coding | Not stated | Exact sequence or answer | Apache-2.0 | Python | Fails: no specialist choice |
| CRMArena-Pro (`huang2025crmarenapro`) | Not re-counted | One CRM | Not stated | Mixed | CC BY-NC 4.0 (README) | Hosted Salesforce organisation | Fails: hosted service |
| E-Bench (`zheng2026ebench`) | 323 | 3 products | Not stated | Database state | No release found | Unknown | Not usable: no public code located |
| STAGE-Claw (`liang2026stageclaw`) | 40 | Personal computing | Not stated | Final state | Not checked | Not checked | Not usable: too few tasks |
| LOCA-bench (`zeng2026locabench`) | Not extracted | Mixed | Not stated | Not extracted | MIT | Not checked | Not pursued: tests long context |
| MS-Eval (`ding2026mseval`) | Not extracted | Built on Toolathlon-GYM | Not stated | Delegation metrics | No release located | Would inherit Docker | Closest to our question; watch for a release |

### Shortlist for A

**1. BFCL multi-turn.** This is the pre-registered second benchmark, and the counts support it.

- *Size:* 200 independent conversations, against 35 test templates in WorkBench. The four variants share conversations, so the independent sample is 200, not 800.
- *Routing content (our count, base variant):* 135 of 200 conversations offer two tool classes, and 133 reference paths use both. The reference paths contain 333 domain turns, a mean of 1.67 per conversation and never more than 2 classes. Routing is therefore shallow.
- *Difficulty:* published base scores are 50.5% for Qwen3-8B, 76.0% for xLAM-2-8B, 39.0% for Qwen3-14B and 6.5% for Gemma-3-12B (score files, 2025-12-16). The first two are away from both floor and ceiling.
- *Work needed:* offer all specialists on every conversation, not only the one or two involved, or the choice is trivial. Connect the simulated tool classes and the state checker to our router loop. Point the harness at a local endpoint.
- *Download:* the four task files are small (the base file is 0.4 MB); the full repository is about 380 MB.
- *Time:* estimate 30 to 60 s per conversation without reasoning text, and about 2 minutes with it. Basis: xLAM-2-8B made a median of 10 model calls and wrote 308 tokens per conversation; Qwen3-8B made 10 calls and wrote 3,516 tokens. I assumed 40 tokens per second for output and reuse of the prompt cache. The router's own calls come on top. At 60 s, one pass over 200 conversations takes about 3.3 hours per condition.

**2. AutomationBench, `simple` domain.** It adds application variety that BFCL lacks.

- *Size:* 200 tasks. The file is identical in releases 1.0.6 and 1.5.0.1 (our comparison).
- *Routing content (our count):* 164 tasks have checks on one app and 36 on two; 59 start with data in two or more apps. Picking one of 14 apps is a real choice, but most routes are one step long.
- *Weakness:* prompts often name the app ("in Salesforce"), so a keyword rule may route well. Haiku 4.5 scores 97% (paper), so a ceiling is possible. No score for a model of our size was found.
- *Provenance:* the paper says its tasks were generated with LLM help from customer use cases.
- *Download:* under 10 MB. *Time:* estimate 10 to 30 s per task, from its one- and two-step design.

**3. AppWorld.** It has the most families (250) and real cross-app work, but the published 4-bit Qwen3-8B result is 3.0%. A router cannot show an effect at that level. Pilot about 30 `dev` tasks first and drop it if the oracle route succeeds on fewer than about 15%. That threshold is a suggestion, not a published rule. *Time:* estimate several minutes per task; reference solutions use a mean of 42.5 API calls on the normal test set and 46.8 on the challenge set (paper, dataset table).

**Recommendation.** Run BFCL multi-turn as the second benchmark. With WorkBench it gives up to 235 independent test units instead of 35, if all 200 conversations are kept for testing. Analyse the two separately before any pooling, because a BFCL conversation and a WorkBench template are different units.

## B. Agent runs with outcomes (H5)

Mixed counts are ours unless marked. For comparison, MAADBench-Full has 5,200 runs, 2,000 tasks, 337 mixed tasks and 674 pairs.

| Set | Runs | Tasks | Repeats | Failed | Mixed | Agents | Format, size | Licence | Outcome label | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **Nebius SWE-rebench OpenHands** (`trofimova2025openhandstrajs`) | 67,074 | 6,306 | Median 10, maximum 34; one model, one scaffold | 52.05% | **1,741 tasks, 38,576 pairs** | Single | Parquet, 2.08 GB | CC BY 4.0 | Repository tests | **Usable now** |
| **Nebius SWE-rebench leaderboard** (`badertdinov2026interpreting`) | 27,348 | 221 | 5 per cell in most configurations | 52.2% | **1,769 cells on 200 tasks, 8,424 pairs** | Single | Parquet, 0.67 GB | CC BY 4.0, with a notice on model outputs | Repository tests | **Usable now** |
| **Exgentic Traces v2** (`exgentic2026traces`) | 10,573 | About 637 | About 20 configurations, one run each | 44.5% | 84 of 100 AppWorld; 81 of 100 SWE-bench; about 241 to 244 of 250 tau2 | Single, five harnesses; tau2 adds a simulated user | Parquet, 469 MB | CDLA-Permissive-2.0 | Benchmark score; an LLM judge for BrowseCompPlus only, as far as the card says | **Usable with stated work** |
| Nebius SWE-agent trajectories | 80,036 | 3,591 | Median 16 | 83.3% | 807 tasks, 220,427 pairs | Single | Parquet, 1.11 GB | CC BY 4.0; Llama 3.1 terms noted | Repository tests | Usable; weaker than the first choice (fewer mixed tasks, older models) |
| Terminal-Bench 2.0 scrape (`yoonholee2026terminalbenchtraj`) | 52,104 rows; 34,462 with steps | 89 | Typically 5 | 60.4% | 1,999 cells on 86 tasks (runs with steps) | Single | Parquet, 221 MB | Apache-2.0 stated by the uploader | Task tests | Usable with care: scraped by a third party, 29,506 rows have no trial identifier, observations cut at 5,000 characters |
| MCPMark logs (`wu2025mcpmark`) | 11,314 in the log set | 127 | Up to 4 | 75.4% in the wider results repository | 531 cells on 101 tasks (22 of the logged models) | Single | JSON, 2.81 GB, 35,959 files | MIT for the logs; results repository has none | Check script | Usable; second reserve |
| SWE-TaskFlow (`slinko2026swetaskflow`) | 25,200 rows | 700 | 3 per cell | 48.8% (Single and Split) | 967 cells on 411 tasks | Single | Parquet, 6.27 GB | **"No additional license is granted"** | Repository tests | Not usable until licensed |
| SWE-Gym OpenHands sampled | 6,055 | 2,438 | Median 2 | 91.9% | 188 tasks | Single | Parquet, 301 MB | None on the card | Repository tests | Not usable: licence |
| SWE-smith trajectories (`tool` split) | 24,100 | 10,637 | Median 1 | 60.9% | 843 tasks | Single | Parquet, 4.22 GB for all splits | MIT | Repository tests | Not suitable: synthetic issues (so described on the Nebius OpenHands card), and few repeats |
| CooperBench (`khatua2026cooperbench`) | Not counted | Over 600 (abstract) | Not established | Not counted | Not established | **Two agents** | 27.1 GB, over 100,000 files listed | MIT | Repository tests | Worth a separate look: a true multi-agent set |
| Parallel subagents study (`cogito233/subagent-study-data`) | Not counted | Not counted | Yes, per card | Not counted | Not established | Main agent with subagents | Archives; card lists up to 4.3 GB for the raw one | CC BY 4.0 | Tests | Not suitable alone: whole-repository tasks, probably few |
| SWE-bench orchestrator comparison (`CharlieLLL/…-20260921`) | 105 audited cells of 150 tasks (card) | 150 | Up to 3 per cell | Varies | Not counted | **Orchestrator and workers** | 23.1 GB | None | Repository tests | Not usable: licence. Best structural match found |
| SWE-smith multi-agent (`UdeM-Mila-Subagents/…`) | Not counted | Not counted | Not established | First 6 records inspected all succeed | Not established | Rewritten from single-agent runs, by its field names | JSON, 493 MB | None, no card | Copied from the source run | Not usable: licence |
| Handoff Debt (`kc-academy/handoff-debt`) | 6,665 (sum of card counts) | 75 | Yes | Not counted | Not counted | Two agents in sequence | 2.34 GB | "other" | SWE-bench tests | Not usable without reading its licence; only 75 tasks |
| HAL traces (`kapoor2025hal`) | 21,730 rollouts (paper) | Nine benchmarks | Varies | Not counted | Not counted | Mostly single | 113 GB | None on the card | Benchmark scores | Not usable: licence and size |
| Toolathlon trajectories | Not counted | Not counted | Not counted | Not counted | Not counted | Single | 2.00 GB | CC BY 4.0, **gated** | Check scripts | Not usable: needs a login |
| AgentSuite logs (tau2, BFCL and others) | tau2: 278 tasks by 30 models (card) | 278 | One per model | Not counted | Not counted | Single | JSONL | None | Benchmark score | Not usable: licence |
| WebArena-Infinity trajectories | 2,329 (card) | 13 environments | Up to 3 models | 0%: card says "successful" trajectories | 0 | Single | 3.05 GB | MIT | Check script | Not usable: successes only |
| SWE-bench experiments, TheAgentCompany experiments | Not counted | Not counted | One run per submission, typically | – | – | Mostly single | Large | No licence detected | Tests | Not usable: licence |
| TRAIL, AgentRx | 148; 170 (abstract) | – | None established | Mostly failures | – | Mixed | 241 MB; 5 MB | MIT, gated; CC BY 4.0, gated | Human annotation | Not usable: gated, small, few successes |
| Who&When family, MAST, AEGIS, TraceElephant, AFTraj | See `data/TRACES.md` and `t7_traces.md` | – | – | – | – | Multi-agent | – | – | – | Unchanged: no outcome, failures only, or injected |

Not found: a public Inspect or METR transcript set with outcomes and repeats, an AssistantBench trajectory release, or a VisualWebArena one. The search was short, so absence is not proven.

### Shortlist for B

**1. Nebius SWE-rebench OpenHands trajectories.** The cleanest design found.

- One model (Qwen3-Coder-480B), one scaffold (OpenHands 0.54.0), one configuration file with temperature 0.7. Runs of one task therefore differ by sampling, not by a changed setting. In MAADBench they differ in temperature.
- 1,741 mixed tasks from 859 repositories, about five times MAADBench's 337. Cluster the bootstrap by repository.
- Every run is long: the shortest has 23 messages and the median is 123.
- 65 runs ended in a timeout or a service error. A further 6,003 hit the 100-step limit, and that is a natural failure.
- *Compute:* 2.08 GB download. Embedding the first four agent steps of every run is about 268,000 short texts, which is feasible on the laptop.

**2. Nebius SWE-rebench leaderboard trajectories.** Fewer tasks but many agents, including open models of 27B to 35B. It tests whether a finding holds across models. Mixed cells cover 200 tasks from 134 repositories, so the task is the unit, not the cell. Six configurations with Qwen 27B or 35B and Gemma 31B give 3,312 runs, 241 mixed cells and 138 tasks.

**3. Exgentic Traces v2, without BrowseCompPlus.** The only one of the three outside coding, with apps and tools as visible domains. Weakness: one run per configuration, so mixed tasks compare *different* models or harnesses. A monitor could score well by recognising the weaker model. Compare within a model, or report it as a secondary set. 563 of all 10,573 runs have status `error` and should be excluded or reported separately.

**Main risk for H5.** At k of 4 or fewer steps, coding agents mostly list files and read the issue. The outcome may not be visible that early. This was not tested. The limit on k exists because of a MAADBench quirk, so a separate k can be justified for this data, but it must be fixed before any model sees it.

## C. Logged routing decisions

| Set | Decisions logged | Ground truth for the choice | Outcome | Licence, size | Verdict |
|---|---|---|---|---|---|
| **WorkBench published runs** (`styles2026workbenchrevisited`) | 24 models by 690 tasks = 16,560 runs, 56,524 tool calls, 31,764 domain turns (our count) | **Yes:** `task_domains` and `ground_truth_actions` | **Yes:** `correct` | MIT, 1.4 MB | **Usable now, development templates only** |
| **BFCL-Result, 2025-12-16** | 109 model configurations by 4 variants; 87,200 runs if every file is complete | **Yes, derived:** reference path names the class of each call | **Yes:** score files list failures | Apache-2.0, about 7.0 GB for multi-turn, 3.7 GB for the result files alone | **Usable with stated work** |
| **Exgentic AppWorld runs** | 2,000 runs, about 10,500 app turns, including start, finish and supervisor entries (our count) | **No:** AppWorld withholds solutions for the test tasks used | Yes | CDLA-Permissive-2.0, part of 469 MB | Usable for outcome-based comparison only |
| Magentic-One in MAST | 2,020 routing steps in 195 runs (`data/TRACES.md`) | No | No | CC BY 4.0 | On disk; imitation only |
| Magentic-One in Who&When | 689 choices, 602 of them WebSurfer (`t7_traces.md`) | Step blame only | All failed | MIT through the repository | On disk; too skewed |
| MAADBench | Fixed agent order | Not a choice | Yes | MIT | Not usable for routing |
| SWE-bench orchestrator comparison | Orchestrator to workers | No | Yes | None | Not usable: licence |
| AgentBake traces | About 1,000 scenarios over 100 agents (card) | No | LLM judge | "other" | Not usable |
| DecisionBench (`decisionbench2026`) | 23,375 task instances (abstract) | Delegation between models | Yes | No release located | Not usable |

**Side check only: model routing, not agent routing.** LLMRouterBench has 391,645 instances and 33 models (`li2026llmrouterbench`). RouterBench has 405,467 samples and 11 models (`hu2024routerbench`).

### Shortlist for C

**1. WorkBench published runs.** Same tasks, tools and domains as our testbed, so the routing label in `PREREGISTRATION.md` section 5 applies almost directly.

- On our 34 training and validation templates: 8,160 runs, 26,856 tool calls and 15,260 domain turns over 340 tasks. 319 of those tasks are mixed across models, and 27.4% of runs fail.
- 70.9% of domain turns fall inside the task's listed domains. Some of the rest are probably helper look-ups in the staff directory, so do not read this as routing accuracy without checking.
- **Main risk: test contamination.** The file also holds runs on the 35 test templates. Filter by template hash before anything else reads it.
- These are single agents with all tools, not a supervisor. Consecutive calls to one domain must be merged into one "turn".

**2. BFCL-Result logs.** Far more decisions and many small models. In the eight model files checked, 178 of 200 base conversations are mixed. **It conflicts with part A:** if BFCL is the live test benchmark, these logs must not train any router evaluated on it.

**3. Exgentic AppWorld.** Real multi-app runs with outcomes, but no label for the right app.

**Shared limit.** Replaying logs scores agreement with a label, not what would have happened after a different choice (`gonuguntla2026replaygap`). It does not replace the live runs.

## Pins and fields for the first choices

### A. BFCL multi-turn

- Repository: https://github.com/ShishirPatil/gorilla, commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`, folder `berkeley-function-call-leaderboard/`
- Files in `bfcl_eval/data/`: `BFCL_v4_multi_turn_base.json`, `_miss_func.json`, `_miss_param.json`, `_long_context.json` (200 lines each); `possible_answer/` for the reference calls; `multi_turn_func_doc/` for the tool descriptions
- Task identifier: `id`. Cluster: the number at the end of `id`. Checked for `miss_func` and `miss_param`: all 200 reference paths match the base conversation with that number. Not checked for `long_context`
- Steps: `question` (scripted user turns), `path` (reference calls as `Class.method`), `involved_classes`, `initial_config`
- Outcome: computed by the harness from final state and responses

### B. Nebius SWE-rebench OpenHands

- https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories, revision `35455389ab51bf5e2306bfd436ef72d0f98bf882`
- Files: `trajectories.parquet` (2,079,503,354 bytes, SHA-256 `14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1`), `tools.json`, `config.toml`, `LICENSE`, `README.md`
- Task: `instance_id`. Cluster: `repo`. Run: `trajectory_id`
- Steps: `trajectory`, a list with `role`, `content`, `name`, `tool_calls`. Outcome: `resolved` (0 or 1)
- **Never model inputs:** `exit_status`, `model_patch`, `gen_tests_correct`, `pred_passes_gen_tests`

### C. WorkBench published runs

- https://github.com/olly-styles/WorkBench, commit `49c7dfd00c03d384ec59ea57374f50b766aa5613`, the commit already pinned in `testbed/splits.json`
- File: `data/results/item_level_results.csv.gz` (1,405,327 bytes, SHA-256 `6035fb112bbb4fb48cd56d643898cac43c42c2d11bc6d2bb0e595d8d31ea2216`; the same at the pinned commit)
- Filter: `run_group == revisited_2026`; map `base_template` to our split through its SHA-256 in `splits.json`
- Task: `task_id`. Steps: `predicted_actions` (the domain is the text before the first dot). Truth: `task_domains`, `ground_truth_actions`. Outcome: `correct`
- Tool results for each step are in the per-model files named in `results_file`

### Other revisions

| Set | Revision |
|---|---|
| `nebius/SWE-rebench-leaderboard-trajectories` | `ed7fa382d5a6bbdd1524a0fde184f76fc88982e8` |
| `Exgentic/traces-v2` | `57f41f452d50ccd31e0827dca702dde50bce2b92` |
| `nebius/SWE-agent-trajectories` | `68195a1450865274106246d0d0296a1d6807b88e` |
| `yoonholee/terminalbench-trajectories` | `04e8940f5b6736a7ce8d22224fe2f2af74163ed2` |
| `HuanzhiMao/BFCL-Result` | `cadd76a8dc62984e7bf15ecaf358f070bae745cc` |
| `zapier/AutomationBench` | `e1d85becb7390225abee492e154712c9a2566098` (1.5.0.1); `4a8e1061254004d9dac807054eed33fad7d1ff14` for the 600-task set |

## Test data touched during this work

- **WorkBench.** Success rates and mixed-task counts were computed on training and validation templates only. Tool-call totals (56,524 and 31,764) cover all templates and involve no outcomes. The first three rows of the file were printed to learn its columns. **They belong to the test split** (tasks calendar-000 to 002) and show the `correct` value of one published model. One multi-domain run by another published model was also printed, without its outcome; its split was not checked. No choice in this note used them. The manager should decide whether to log this.
- **BFCL.** Overall scores and mixed counts were read for eight published models, and one failed conversation was opened. If BFCL becomes a confirmatory benchmark, record this in the pre-registration.
- **Part B sets.** Outcome columns were read in full to count mixed tasks. No text was related to outcomes.

## What could not be confirmed

1. **Speed and success on the laptop** for every part A benchmark. No published score for an 8 to 12 billion parameter model on AutomationBench was found.
2. **Whether the first few steps of a coding run carry any outcome signal.**
3. **Exact task count in Exgentic.** Six runs in each tau2 domain have no task identifier, so totals can be off by one per domain. Whether any tau2 score there used an LLM-judged check was not established.
4. **How the Nebius OpenHands runs were selected.** The card does not say whether any runs were dropped before release. 67,074 runs give 61,604 distinct task and patch combinations, so some repeats end in the same patch.
5. **CooperBench:** number of runs, repeats per task and share of failures.
6. **BFCL-Result completeness.** 109 configurations were counted from file names; only a few files were opened.
7. **Rights in model outputs.** Several sets contain text from commercial models. The Nebius notice says users must check each provider's terms. This is a question for the author, not settled here.
8. **Peer review.** Many sources are 2026 preprints or dataset cards. New CSV rows are at abstract level and were checked on arXiv pages, not through the API.
