# t1_routing: learned routing and orchestration for LLM multi-agent systems

Search date: 27 December 2026. Keys refer to `t1_routing.csv`. 85 rows: 82 distinct papers screened (one work has two arXiv entries) and 2 software repositories; 26 papers read in full.

## 1. Search strings and sources actually used

arXiv API: `id_list` lookups succeeded for the 8 arXiv seeds and one batch of 63 further IDs. Keyword searches returned HTTP 429 every time, so **no arXiv keyword search was completed**. For 12 late additions the batch lookup also returned 429, and metadata came from the arXiv abstract page (`publisher_page` in the CSV).

Web search queries (paraphrased where long):
- WorkflowOps title; "LangChain Switchyard"; Conductor ICLR 2026; EvoRoute; AOrchestra; AnyMAC; Puppeteer; ProMAS; semantic-router
- LLM multi-agent routing, world model, predicted next state embedding, JEPA orchestrator, latent agent selection
- latent world model predicts next workflow state to choose the next agent
- action-conditioned latent dynamics model predicts next state embedding to select which LLM agent to call next, joint-embedding predictive router
- JEPA, LLM agent trajectories, tool selection, routing
- world model orchestrator, simulate delegation
- next speaker selection, learned lightweight router replaces supervisor
- next agent selection, value function, non-LLM policy
- distil supervisor routing into a small classifier
- partial trajectory value model, process reward
- random or round-robin baseline, learned orchestrator
- orchestration overhead, supervisor share of latency and tokens (two variants)

Other sources: arXiv HTML full texts, GitHub API and raw files, ACL Anthology, Semantic Scholar citations API.

## 2. Snowballing

- **Backward:** reference lists and baseline tables of the seeds read in full. This gave GPTSwarm, AFlow, G-Designer, AgentPrune, DyLAN and MaAS. It was a check of related work and baselines, not a screen of every reference.
- **Forward (Semantic Scholar "citations"):** MasRouter (153 citing papers), Puppeteer (161), AnyMAC (34), ProgRouter (7), STRMAC (6), ProMAS (6), TabAgent (1). This gave The Control-Flow Tax, RouteGuard, TeamRoute, ParaManager, BoundaryRouter, the component-replacement review and CERA-MoA. WorkflowOps returned none.
- **Not done forward:** Symphony-Coord, SkillOrchestra, SLM routers, MeterRouter, SupervisorAgent, AgentBalance, EvoRoute, AOrchestra, Conductor.
- The lists for the first three were filtered by title keyword (route, orchestrate, world, latent, supervisor), so papers with other titles were missed. Most of the roughly 100 titles left were not opened. Unopened titles that look relevant: 2611.07495, 2610.07556, 2610.13144, 2608.04588, 2606.11440, 2605.14483, 2607.10836, 2509.05651.

## 3. Seed verification

| Identifier | Title given | Title found | Status |
|---|---|---|---|
| arXiv:2502.11133 (ID not given in brief) | MasRouter | MasRouter: Learning to Route LLMs for Multi-Agent Systems (ACL 2025) | OK |
| arXiv:2602.00966 | Symphony-Coord | exact match | OK |
| arXiv:2602.19672 | SkillOrchestra | exact match | OK |
| arXiv:2608.00030 | SLMs as Multi-Agent Routers | exact match | OK |
| arXiv:2610.07860 | WorkflowOps | exact match | OK |
| arXiv:2608.25992 | ProgRouter | exact match | OK |
| arXiv:2611.34327 | MeterRouter | exact match | OK |
| arXiv:2510.26585 | Stop Wasting Your Tokens | exact match (ICLR 2026) | OK |
| arXiv:2512.11426 | AgentBalance | exact match | OK |
| arXiv:2601.02695 (no ID given) | EvoRoute | EvoRoute: Experience-Driven Self-Routing LLM Agent Systems (ACL 2026) | OK |
| arXiv:2602.03786 (no ID given) | AOrchestra | AOrchestra: Automating Sub-Agent Creation for Agentic Orchestration | OK |
| arXiv:2512.04388 (no ID given) | "the Conductor", ICLR 2026 | Learning to Orchestrate Agents in Natural Language with the Conductor (ICLR 2026) | OK |
| github.com/NVIDIA-NeMo/Switchyard | LangChain Switchyard | NVIDIA NeMo Switchyard; no LangChain project of this name was found | **MISMATCH** (owner) |
| github.com/aurelio-labs/semantic-router | semantic-router | Semantic Router | OK |

No arXiv seed was missing or resolved to a different paper.

## 4. Synthesis

**Settled**

Small non-LLM or small-LM components can make routing decisions quickly. Reported decision times are 2.7 ms (`levy2026tabagent`, Section 5), 11.9 ms on an H200 (`jiang2026ceramoa`, Table 6), under 100 ms (`guan2026symphony`, Section 4.4) and 120 ms (`kondapalli2026slm`, Table 6). Speed of the decision is therefore not a contribution by itself.

Learned next-agent selection from current state is also established. `wang2025strmac` embeds the state with a small encoder and matches it to agents at each step. `wang2025anymac` uses a small transformer, `dang2025puppeteer` a policy-gradient orchestrator, and `rajib2026gated` a gated state with policies over role and LLM. `li2026progrouter` goes one step further and predicts an outcome for each candidate before choosing.

**Contested**

*Whether learned routing beats trivial policies.* Results depend on which floor is included:
- In `critiqueroute2026` (Table 1), RouterDC scores 0.575 and random 0.561, and always calling the strongest agent scores 0.859, above every learned router.
- In `wang2026skillorchestra` (Table 1), KNN, MLP and BERT routers score 24.7 to 26.5, below always-largest at 33.8.
- In `li2026progrouter` (Table 1), always using one 35B model gives 97.1% against 93.0% for the router, at higher energy.
- In `levy2026tabagent` (Table 1, Appendix M), sub-agent routing is statistically tied with the best fixed default.
- In `rederef2026` (Table 1), random delegation with retries matches learned delegation on success (96.46 against 96.65); learning only saves tokens and calls.
- In favour of routing, `guan2026symphony` (Table 2) reports 86 against 52 for random and 48 for round-robin, on 100 test items.

*Whether agent choice matters as much as LLM choice.* Replacing role selection by random selection costs `rajib2026gated` 2.2 points on GSM-Hard, and replacing LLM selection costs 14.0 (Table 2). `yue2025masrouter` shows the same direction with smaller gaps (Table 3). In a testbed where every agent uses the same local LLM, the larger of these two effects is absent. The effect available to a role router may be small.

*Whether better routing improves outcomes.* `decisionbench2026` (Section 6.1) doubles routing fidelity with no change in quality across 23,375 task rows. `zhang2026replacement` finds only four routing records among 94 component-replacement comparisons and separates local decision accuracy from task benefit. `sun2026routeguard` (abstract) shows that gate AUC does not determine routing gain. Offline routing accuracy cannot stand in for task success.

*Whether LLM supervision can be made smaller.* An 8B orchestrator trained by SFT remains 11.5 points below a frontier one in `ruan2026aorchestra` (Table 3). `controlflowtax2026` finds that two cheap general LLM routers failed to save cost on its first task because they triggered more generation calls (Section 5.2). A router's effect on trajectory length matters more than its price.

*Whether predictive objectives help.* The evidence is thin. `jepaaudit2026` reports a structured null for JEPA auxiliaries in LLM fine-tuning, and `foresight2026` reports that agents often gain nothing from a world model used as a tool. `promas2026` predicts latent transitions on agent logs, but for error forecasting, where it stays behind an offline method (22.97 against 31.89, Table 1).

**Missing**

1. We found no router that chooses an agent from a predicted next-state embedding.
2. We found no comparison of a predictive objective with logistic regression, gradient-boosted trees, a supervised transformer and masked pretraining on the same routing data.
3. Random, round-robin and static policies rarely appear together. Among full reads only `guan2026symphony` includes all three.
4. The routing step's share of time is almost never measured. `controlflowtax2026` is the one stepwise measurement found.
5. Non-inferiority designs with a stated margin are absent from the routing papers read. `levy2026tabagent` has the closest live test, with 24 tasks and an interval of about ±18 points.
6. Few papers use local open models on modest hardware. `li2026progrouter` and `masprm2025` come nearest, both on GPUs.

**What this means for the project**

A positive H1 result would confirm something already shown in other settings, so its value would lie in the design: per-step decisions, open models, all floors, a margin fixed in advance. H2 is the only hypothesis with a clear gap, and prior evidence leans against it. Engineered features carry the signal in `levy2026tabagent`, where raw text or embeddings collapse, so a JEPA over embeddings could lose to boosted trees on trace features. A 2-point margin will need far more tasks than most of these papers use.

## 5. Answers to the questions

**Q1. Routing from a predicted next-state embedding, latent world model or JEPA?** None found. The closest designs, by component:
- *Predicts an outcome per candidate, then routes:* `li2026progrouter`. Eq. 3 is `y_hat_t = P(s_t, m_t)`, trained on the realised change in a hand-designed progress score, `y_t = g(s_{t+1}) - g(s_t)` (Eq. 15). The target is a scalar, and it routes the LLM only.
- *Predicts a latent transition on agent traces:* `promas2026`, whose architecture caption says the history "is encoded into a latent state s_{t-1} to predict the cluster distribution and transition risk" (Fig. 1; Eqs. 9 and 10). It routes nothing.
- *Routes agents from a latent state:* `wang2025strmac` (Eqs. 3.1 to 3.3). It embeds the current state only.
- JEPA with several agents exists only in reinforcement learning (`majepa2026`, abstract).

**Q2. Seed competitors.** "Laptop" is our judgement for 24 GB Apple silicon with local models. It was not tested.

| Key | Code, licence, last commit | Training code / data | Benchmarks and backbones | Laptop? |
|---|---|---|---|---|
| `yue2025masrouter` | github.com/yanweiyue/masrouter, Apache-2.0, 2025-10-29 | run scripts and loaders; no weights seen | MMLU, GSM8K, MATH, HumanEval, MBPP; four API models | Router yes; needs a local model pool |
| `guan2026symphony` | none found | no | GSM8K, BBH, MedicalQA; DeepSeek-V3, GPT-5-nano | Method simple enough to reimplement |
| `wang2026skillorchestra` | github.com/jiayuww/SkillOrchestra, Apache-2.0, 2026-03-25 | learning code; FRAMES splits | QA sets, MATH, AMC23, FRAMES; orchestrators Qwen2.5-3B, Qwen3-8B | Orchestrator yes; published pools (70B, GPT-5) no |
| `kondapalli2026slm` | none found | no; private logs | 11 production agents; Qwen3-0.6B | Model size yes; not reproducible |
| `cheng2026workflowops` | none found | nothing trained | authors' task sets; gpt-5 | Matcher yes; results no |
| `li2026progrouter` | none found | no | HumanEval+, MBPP, MATH-500, ASQA; local models through Ollama | Partly; its 80B coordinator will not fit |
| `xu2026meterrouter` | none found | no | five benchmarks; gpt-oss-20b/120b, MiniMax-M3 | Policy yes; pool no |
| `lin2025supervisoragent` | github.com/LINs-lab/SupervisorAgent, Apache-2.0, 2026-03-02 | nothing to train | GAIA and five others; API models, Qwen3-32B | Possible with smaller models, untested |
| `cai2025agentbalance` | github.com/usail-hkust/AgentBalance_, no licence, 2025-10-08 | training script, loaders | MMLU, MATH, HumanEval; 14 Qwen/DeepSeek models | Router yes; full pool no |
| `zhang2026evoroute` | github.com/bingreeky/evo-route returned 404 | no | GAIA, BrowseComp+, HotpotQA, DS-1000, DDXPlus; API models | Not with the published pool |
| `ruan2026aorchestra` | github.com/FoundationAgents/AOrchestra, Apache-2.0, 2026-12-23 | no SFT code or trajectories seen | GAIA, Terminal-Bench 2.0, SWE-Bench-Verified | Unlikely |
| `nielsen2025conductor` | none found | no | seven reasoning sets; frontier workers | 7B policy yes; workers no |
| `switchyard` | github.com/NVIDIA-NeMo/Switchyard, Apache-2.0, pushed 2026-12-27 | library | its own benchmarks, not reviewed | Yes, as a proxy |
| `semanticrouter` | github.com/aurelio-labs/semantic-router, MIT, pushed 2026-12-23 | library | none reviewed | Yes; quickstart runs locally |

**Q3. What is routed?**
- *Agent or role:* `guan2026symphony`, `kondapalli2026slm`, `cheng2026workflowops`, `wang2025strmac`, `wang2025anymac`, `dang2025puppeteer`, `rederef2026`; `critiqueroute2026` (agents are different LLMs)
- *LLM only:* `li2026progrouter`, `zhang2026evoroute`, `decisionbench2026`, `switchyard`
- *Role and LLM:* `rajib2026gated`, `yue2025masrouter` (plus mode), `xu2026meterrouter` (plus edges), `wang2026skillorchestra` (mode, then an LLM-tool pair)
- *Topology or workflow:* `cai2025agentbalance` (plus LLM), `nielsen2025conductor`, `lamas2026latency`, `dynaflow2026`, `imacs2026`
- *Tool or mixed closed-set decisions:* `levy2026tabagent`, `semanticrouter`; `ruan2026aorchestra` creates agents with chosen tools and model
- *Next workflow step:* `controlflowtax2026`
- *Nothing:* `lin2025supervisoragent`, `promas2026`, `masprm2025`

**Q4. Floor baselines** ("ablation" means one module was randomised, not a random router)

| Key | Random | Round-robin | Static |
|---|---|---|---|
| `guan2026symphony` | yes | yes | yes |
| `levy2026tabagent` | chance level | no | yes |
| `critiqueroute2026` | yes | no | yes (strongest agent) |
| `wang2025strmac` | yes (random chain) | no | fixed topology (MacNet) |
| `wang2025anymac` | yes (random graph) | no | yes (fixed topologies) |
| `rederef2026` | yes | no | no |
| `promas2026` | yes (attribution, not routing) | no | no |
| `yue2025masrouter`, `xu2026meterrouter`, `rajib2026gated` | ablation | no | yes |
| `cai2025agentbalance` | ablation | no | no |
| `wang2026skillorchestra`, `li2026progrouter`, `zhang2026evoroute`, `nielsen2025conductor`, `lamas2026latency`, `imacs2026`, `dang2025puppeteer` (single models) | no | no | yes |
| `kondapalli2026slm`, `cheng2026workflowops`, `lin2025supervisoragent`, `controlflowtax2026`, `decisionbench2026` | no | no | no |
| `ruan2026aorchestra`, `dynaflow2026`, `masprm2025` | no | no | single-model or single-pass settings only |

**Q5. Gains, and the routing step's own share.** Gains per paper are in `headline_result`. Measurements of the routing or control step itself:
- `controlflowtax2026`, Section 1: routing takes 42.5% of reference cost, 66.5% of input tokens and **19.4% of elapsed time** in a three-step document workflow. Replacing it cut time by 33.2% on the first task and 12.9 to 14.4% on three others. The first figure exceeds the 19.4% share, so it includes shorter trajectories.
- `lin2025supervisoragent`, Table 6: the supervisor uses about 15.45% of baseline tokens. It intervenes and does not route.
- `cheng2026workflowops`, Table 7: replacing LLM matching did not reduce wall time (605 s against 207 s), because agent creation dominates.
- Small routers against generation time: under 1% (`jiang2026ceramoa`), 3.56% (`zheng2025disrouter`). These are shares after replacement, not what a supervisor costs.

If routing takes a fraction *f* of elapsed time, removing it cannot cut time by more than *f* unless the trajectory also changes. At 19.4% that is a speed-up of at most 1.24 times. This is one workflow; our share must be measured.

**Q6. WorkflowOps.** The paper exists, and the description "embedding fast path with LLM fallback" is only partly right.
- *Design:* gpt-5 splits a task into 3 to 7 subtasks. Each is matched to an agent by all-MiniLM-L6-v2 cosine similarity, taking the best score. A first-order Markov transition matrix, bootstrapped from about 65 synthetic workflows, then suggests ordering edges (Sections 4.1 and 4.2).
- *Trigger:* best similarity below 0.45. The LLM stage is described as optional. It judges whether an existing agent is adequate or a capability gap exists, and a gap leads to creating a new agent. It is not an LLM re-route among existing agents.
- *Timing:* the whole workflow is planned before execution. There is no decision after each step.
- *Results:* 0.890 on Mixed against 0.751 for MetaAgent (Table 1). Against an LLM matcher, 14.8 calls instead of 17.7 and 43.6k tokens instead of 48.0k (Table 2), with longer wall time (Table 7).
- *Caution:* the abstract's ">80% fewer LLM routing calls" rests on a counting argument in Section 4.1. Total calls fall by about 16%.

## 6. Threats to our novelty

1. **`levy2026tabagent`**: boosted trees on trace features already replace LLM decision heads, with a live test and LLM fallback. This covers much of H1 and supplies the H2 baseline most likely to win.
2. **`controlflowtax2026`**: already replaces the LLM next-step chooser after each step and measures the routing share. Our ceiling check is not new as an idea.
3. **`wang2025strmac` and `wang2025anymac`**: small state encoders choosing the next agent at each step.
4. **`li2026progrouter`**: predicts the consequence of each choice and routes on it. A reviewer may call ours the same with a vector target.
5. **`promas2026`**: predicts latent transitions on agent traces and uses the risk to flag errors, which is close to H5.
6. **`rajib2026gated`**: per-step state-conditioned routing with open models.

What appears unclaimed: a JEPA-type objective for agent routing, and a controlled comparison of that objective with simpler ones. "First to route agents without an LLM" and "first to use embeddings of workflow state" are both false.

## 7. Limits of this search

- No arXiv keyword search succeeded, so discovery relied on a general web search tool and citation links. "None found" in Q1 is a statement about this search, not proof of absence. OpenReview and OpenAlex were not searched.
- "Read in full" means the full text was retrieved and the method, main results, ablations and selected appendices were read. Proofs, prompts and case studies were mostly skipped.
- Five `abstract` rows also carry a number read in the body, with its location. The notes say so.
- Many papers are recent preprints and unrefereed. No code was executed and no result reproduced.
- Repository checks covered file listings, licences and dates only. For the two software libraries the date is the last push, not a confirmed commit on the main branch. The Uno-Orchestra, LAWA and TACIT-Switch repositories were not checked.
- "None found" for code means no link in the full text. A public repository may exist.
- Venues marked "per arXiv comment" were not checked with the publisher.
- Not established: ProgRouter seed variation, router latency in MeterRouter, AnyMAC and ProgRouter, and first release dates of the two libraries.
