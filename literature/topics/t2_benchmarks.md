# t2_benchmarks: LLM routing benchmarks and candidate testbed benchmarks

Search date: 2026-12-27. Data file: `t2_benchmarks.csv` (67 rows: 37 at `full` depth, 30 at `abstract` depth, 3 excluded). Bracketed words such as [li2026llmrouterbench] are keys in that file.

"Full" means the full text was retrieved and the CSV fields were taken from it. For most of these papers I read the results, set-up and limitations sections closely and not every appendix.

Three senses of routing are kept apart here. **Model routing** picks which LLM answers. **Agent routing** picks which agent acts next, which is our problem. **Tier routing** picks a model price class at each step. Most of the evidence is on model routing.

## Search strings and sources used

| Source | What was run | Outcome |
|---|---|---|
| arXiv API | Seed `id_list`; searches on LLM routing benchmarks, routers against random baselines, RouterBench and RouteLLM successors | Seeds resolved. Later searches were blocked by HTTP 429 |
| arXiv API, all failed with 429 | `abs:"multi-agent" AND abs:"routing accuracy"`; `abs:"orchestrator" AND abs:"ground-truth" AND abs:routing AND abs:benchmark`; `abs:router AND abs:"best single model" AND abs:benchmark`; `abs:JEPA AND abs:"multi-agent" AND abs:LLM`; `ti:"BFCL" OR ti:"Berkeley Function Calling"` | No results obtained |
| arXiv abstract and HTML pages | Metadata for non-seed papers; full text | Used for all `full` rows |
| General web search | LLM router benchmark; random router baseline "does not outperform"; ground-truth route multi-agent benchmark; supervisor and specialist task benchmarks; small-model results on WorkBench, BFCL and AppWorld | Leads only |
| Semantic Scholar | Citing papers (next section) | Partly rate-limited, completed on retry |
| GitHub API and raw files | Licence, last push, file listings, WorkBench and BFCL task files, BFCL leaderboard CSV | Rate-limited near the end; unchecked repositories are marked `no` |
| PMLR | BFCL paper page | Metadata only |
| DBLP | BFCL title | Blocked by a bot check; not pursued |

## Seeds snowballed

**Forward** (Semantic Scholar citing papers, screened by title, then abstract):

| Paper | Citing papers returned |
|---|---|
| LLMRouterBench | 80 |
| TwinRouterBench | 14 |
| CypherMAS | 0 |
| MAESTRO | 13 |
| RouterBench | first 300; more exist |
| RouteLLM | first 200; more exist |
| WorkBench (not a seed) | 86 |

Forward search was the most productive step. It found [lu2026routingplateau], [wang2026misguided], [lee2026tasktype], [fievet2026whyhard], [kumar2026hybridrouting], [sun2026routeguard], [cheng2026controlflowtax] and [clawarenateam2026].

**Backward**: reference lists of the four named seeds were filtered by keyword and scanned for routing and benchmark titles. RouterBench and RouteLLM were not snowballed backward.

## Seed verification

All six resolved on the arXiv API to the title given in the brief. There was no `MISMATCH` and no `NOT_FOUND`.

| Identifier | Title in the brief | Title found | Status |
|---|---|---|---|
| arXiv:2601.07206 | LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing | Same | OK |
| arXiv:2605.18859 | TwinRouterBench: Fast Static and Live Dynamic Evaluation for Realistic Agentic LLM Routing | Same | OK |
| arXiv:2611.33242 | CypherMAS: Benchmarking Routing Reliability in LLM-Based Multi-Agent Systems | Same; authors also match | OK |
| arXiv:2601.00481 | MAESTRO: Multi-Agent Evaluation Suite for Testing, Reliability, and Observability | Same | OK |
| arXiv:2403.12031 | RouterBench (no ID given) | RouterBench: A Benchmark for Multi-LLM Routing System | OK |
| arXiv:2406.18665 | RouteLLM (no ID given) | RouteLLM: Learning to Route LLMs with Preference Data | OK |

## Synthesis

### Settled

**Simple baselines are strong.** Across 21 routers and five benchmarks, average accuracy for the best five differs by 0.22 points, and kNN is second [lu2026routingplateau]. kNN also matches or beats graph and attention routers in [li2025knnrouting]. A clustering method with no neural training leads the accuracy table in [li2026llmrouterbench].

**All routers sit far below the per-query oracle** [li2026llmrouterbench, lu2026routingplateau, lu2025routerarena]. Part of that gap is not reachable. An oracle built from single stochastic runs counts luck as skill [chen2026routingoracle, fievet2026whyhard], and identical reruns changed 5.37% of model-question results in [lee2026tasktype].

**Router accuracy alone can mislead.** Trained routers in [garg2026unsolvability] matched the majority-class rate, and so did routers given random features or shuffled labels.

### Contested

**Whether learned routing beats a fixed choice.** Against uniform random it usually does. Against the best single model the results split: gains of up to 4% in [li2026llmrouterbench], but losses in most settings in [huang2025routereval] and no gain on unseen tasks in [fievet2026whyhard]. Against a random mixture at the same cost, none of the commercial routers tested wins [wang2026misguided]. RouterBench reported a similar result in 2024 [hu2024routerbench].

**What a gain consists of.** A static table from task type to model recovered 21 of 29 recoverable questions in [lee2026tasktype]. In [kumar2026hybridrouting], outcomes followed how often a router chose each tier more than which tasks it chose them for. In [sun2026routeguard], a gain held when prompts were the sampling unit and vanished when task groups were.

**Whether deciding later, with more state, helps.** This bears directly on our idea. [lu2026routingplateau] suggests partial trajectories as the missing input. [handoffcurves2026] tested mid-run handoff from embeddings of the conversation so far and found no established benefit over choosing once at the start.

**Whether better routes give better outcomes.** In [decisionbench2026], route fidelity doubled and quality stayed flat. In [yang2026twinrouterbench], offline and live rankings differ. [gonuguntla2026replaygap] argues that replayed logs mis-score agent routing because one changed step alters the rest of the run (abstract only).

**Whether a supervised team helps at all.** On WorkBench a centralised team scored 0.621 against 0.629 for a single agent [kim2025scalingagents], and removing one agent improved success in [agentsthatmatter2026]. With a 3B local model on question-answering and code tasks, repeated sampling matched or beat coordination at equal or lower token cost [yagubyan2026sampling]. Those tasks need no specialist tools, so the last result does not transfer directly.

### Evidence on agent routing itself

This is thinner. A fine-tuned encoder reached 89.59 F1 against 41.51 for zero-shot GPT-4o in [bala2026setvalued], but the labels come from a scheme the encoder was trained on and GPT-4o was not. AgentRouter ties with always using the best agent on 2Wiki [agentrouter2025]. A small classifier routed correctly about 90 to 92% of the time in roughly 0.35 seconds [shu2024mac]. On 26 cases, TF-IDF scored 92% and an LLM 100% [orchestrabench2026].

### Missing

1. No paper found here routes between agents from a predicted next-state embedding.
2. No public benchmark found gives human-checked next-agent labels at scale together with executed task success.
3. Few agent-routing papers include random, majority, static-order and kNN baselines together.
4. I found no published WorkBench score for a model of 14B parameters or fewer.

### What this means for our design

- Baselines: uniform random, random with the router's own agent frequencies, majority agent, static order, task-type lookup, kNN on the same embeddings, best single agent, and one agent with all tools.
- Report task success from live runs first, and offline route accuracy second.
- Repeat runs, estimate the oracle from separate runs, and resample by task template.
- Before training, measure whether agent choice changes success at all. If the gap between a static order and an oracle route is small, no router can show a gain.

## Answers to the topic questions

### 1. Do learned routers beat random, static or best-single baselines?

They usually beat uniform random. They often fail to beat the best single model or a cost-matched random mixture.

| Key | Result | Location |
|---|---|---|
| [li2026llmrouterbench] | Accuracy pool: Random 48.79, best listed single model 68.01, RouterDC 61.33, Avengers 71.94, Oracle 91.64 | Table 11 |
| [li2026llmrouterbench] | Cost pool: Random 53.45, GPT-5 65.96, OpenRouter 49.67, best Avengers-Pro 68.58. OpenRouter uses a different pool and lacks one score | Table 12 |
| [lu2026routingplateau] | kNN 76.95, best 77.01, HybridLLM 66.12 | Table 1 |
| [wang2026misguided] | Commercial routers minus cost-matched random: -1.0 +/- 1.8 to -10.5 +/- 2.8 points | Table 1 |
| [kumar2026hybridrouting] | RouterBench sample: always-strongest .800; four routers .683, .300, .300, .400 | Table 5 |
| [fievet2026whyhard] | No learned router beats static selection on unseen task groups; two lose 15.4 and 20.5 points on Terminal-Bench | Table 6 and text |
| [lee2026tasktype] | Of 294: best single 245, task-type table 266, oracle 274 (table fitted on the same items) | Table 4 |
| [hu2024routerbench] | No router significantly better than the Zero router on the main set; all beat it on the RAG set | Section 5.3, Figures 4 and 6 |
| [ong2024routellm] | MT-Bench APGR: random 0.500, best 0.802. GSM8K, arena data only: all below random (0.438 to 0.475 against 0.497) | Tables 1 and 3 |
| [li2025knnrouting] | AUC: random 40.35, kNN 52.68, linear 53.14, attention 47.25 | Table 2 |
| [garg2026unsolvability] | Majority 79.3%; trained routers 79.27 to 79.40 | Tables 14 and 15 |
| [routeabilitybench2026] | Share of oracle gap closed: -0.135, -0.147, -0.324 and +0.081 | Section 4 |
| [agentrouter2025] | 2Wiki F1: 74.86 against 74.89 for the best agent; 77.02 when five agents are combined | Table 2 |
| [yang2026twinrouterbench] | Trained router 75/100 for $25.66; always Opus 4.6 74/100 for $54.73 | Table 2 |

The last row is the clearest cost gain in the set. It covers two repositories.

### 2. Recommended task benchmarks

**First choice: WorkBench** [styles2024workbench, styles2026workbenchrevisited]

- **Fit:** email, calendar, analytics, project management and CRM tools form five specialists. Two papers already run multi-agent teams on it [agentsthatmatter2026, kim2025scalingagents].
- **Licence and size:** MIT. 690 tasks from 69 templates; 210 are multi-domain. Runs in plain Python on small CSV databases.
- **Scoring:** the final database state must match. No judge and no simulated user.
- **Success rates:** no result found at 14B or below. Nearest: Mistral Small 4 38.3%, Qwen3.5-flash 70.7%, GPT-3.5-turbo 31.3% (2026 paper, Table 1); Mixtral-8x7B 16% with all tools (2024 paper, Table 5).
- **Does agent choice matter?** Only indirect evidence. Limiting GPT-4 to the needed toolkits raised accuracy from 43% to 49% (Table 5). The repository's own results for one newer model go the other way.
- **Pitfalls:**
  - 122 of 690 tasks need no action (my count), so doing nothing scores about 18%.
  - Each template yields ten near-duplicates, so split by template. The effective sample is nearer 69 than 690.
  - By my count only 37 multi-domain tasks write to more than one domain, so many routes are short.
  - Use the 2026 corrected ground truth. The tasks have been public since 2024.
  - The supplied runner calls a hosted API and needs changing for a local endpoint.

**Second choice: BFCL multi-turn** [patil2025bfcl, carefulbench2026]

- **Fit:** eight stateful tool classes (files, vehicle, trading, travel, messages, posts, tickets, maths) can be grouped into four to six specialists.
- **Licence and size:** Apache-2.0. 800 items, but these are four variants of the same 200 conversations, so treat n as 200.
- **Scoring:** state and response checks with scripted user turns. No judge.
- **Success rates** (project leaderboard file, overall / base): xLAM-2-8B 70.00 / 76.00; Qwen3-8B 41.75 / 50.50; Qwen3-14B 34.75 / 39.00; Llama-3.1-8B 11.12 / 13.00; Gemma-3-12B 5.75 / 6.50. These are away from floor and ceiling for the better small models.
- **Pitfalls:** at most two classes per conversation, so routing is shallow. All specialists must be offered each time or the choice is trivial. Extra calls are not penalised, a clarifying question counts as failure, and 322 of 734 base reference turns are destructive without confirmation [carefulbench2026, Section 3].

**Third choice, stretch only: AppWorld** [trivedi2024appworld]

- **Fit:** nine apps and real cross-app work, scored by state-based unit tests. Apache-2.0, 750 tasks.
- **Success rates:** untuned multi-agent Qwen2.5-Coder-7B 5.9%, Qwen2.5-Coder-14B 20.2%, Phi-4-14B 30.9% on Test-N [prost2025, Tables 1 and 3].
- **Pitfall:** near the floor, so a routing effect may be undetectable. Agents must write code.

**Before committing**, run a pilot of about 50 tasks on WorkBench and BFCL with the chosen local model. Compare a static order, random routing and an oracle agent set. I ran neither benchmark, so fit and speed on the laptop are untested.

**Rejected:** tau-bench and tau2-bench need an LLM user simulator [yao2024taubench, barres2025tau2bench]. ToolSandbox uses GPT-4o as the user and has an unclear licence [lu2024toolsandbox]. MultiAgentBench relies on LLM milestone scoring [zhu2025multiagentbench]. MAESTRO uses hosted models and a judge [ma2026maestro]. ClawArena-Team is judge-free but has 41 scenarios and a 31B worker model [clawarenateam2026].

### 3. CypherMAS

It exists as described [kostromin2026cyphermas]. The task is synthetic with a provable minimum number of calls: 624, 96, 100 and 600 for Chain, Star, Bipartite and Ring at 25 agents (Table 1). Code, configurations, prompts and results are public at https://github.com/Andoree/CypherMAS. **I found no licence file**, so reuse rights are not granted by default.

I advise against it as our testbed. Agents already know the graph and the target, so there is no specialist to choose. Small models also fail: Qwen3.5-9B scores 0.01 on both Chain and Star in strict mode.

### 4. Benchmarks with ground-truth routes

| Key | What the route label is | Usable for next-agent accuracy? |
|---|---|---|
| [bala2026setvalued] | Set of agents out of 12, for 3,000 prompts, from a labelling scheme | Yes, for one-shot choice. Not human gold, and no execution |
| [styles2024workbench] | Domain labels plus reference actions | Yes, after derivation. Gives the agent set; read-only steps and order are not fixed |
| [patil2025bfcl] | Classes used plus reference call path | Yes, after derivation. Shallow, and other valid paths exist |
| [shu2024mac] | Correct agent per turn, about 100 per set | In principle; public release of the labels not confirmed |
| [orchestrabench2026] | One of four action types, 26 cases | Too small; no code URL found |
| [yang2026twinrouterbench] | Model tier per step, 970 steps | No; tier, not agent |
| [kostromin2026cyphermas] | Shortest path on a known graph | No; protocol following |
| [li2026llmrouterbench], [hu2024routerbench], [huang2025routereval] | Outcome of every model per query | No; best model, not agent |

## Threats to our novelty

No paper in this topic predicts a next-state embedding for each candidate agent and routes from it. Topics t1, t4 and t5 cover that question more directly. Parts of the idea are taken:

- **Small non-generative model replaces the LLM's next-step decision:** [cheng2026controlflowtax] reports 49.6% lower cost and 33.2% less time on its first task (Table 4). [jevagent2026] and [reflexjev2026] are close relatives (abstract only); the second includes fallback to a strong LLM. "Fast router with LLM fallback" is therefore not new.
- **Success predicted from the state so far, at each step:** [handoffcurves2026]. It predicts success and cost, not a latent state.
- **Small trained encoder beats an LLM at choosing agents:** [bala2026setvalued].
- **Learned agent or team routing:** [agentrouter2025], [liang2026teamroute], [unoorchestra2026].

What remains open is whether a latent-prediction objective adds anything over a supervised classifier or kNN on the same embeddings. [lu2026routingplateau] gives reason to expect a small or null effect.

## Limits of this search

- Five planned arXiv searches never ran because of rate limits, including the one pairing JEPA with multi-agent LLMs. Coverage rests heavily on citation links.
- Citing papers were screened by title. RouterBench and RouteLLM have more citations than were retrieved.
- Non-seed arXiv papers were checked on their arXiv pages, not through the API. Venues come mainly from arXiv comments and were not confirmed with the publisher.
- Many papers date from the second half of 2026 and are not peer reviewed.
- Repository dates are last-push dates, not commit dates. Repositories marked `no` were not checked.
- "No random baseline found" and "no code link found" mean that my reading and text search did not find one.
- The WorkBench and BFCL counts marked as mine come from inspecting the public task files. They are not published figures.
- GAIA, AssistantBench, WorkArena and SWE-bench were not assessed as testbeds.
