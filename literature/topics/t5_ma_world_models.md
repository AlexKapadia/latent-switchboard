# t5_ma_world_models: multi-agent world models and world models for LLM agents

Review date: 2026-12-27. 66 papers recorded, 23 read in full, 43 from the abstract only. Keys refer to `t5_ma_world_models.csv`. "Read in full" means the main body; appendices were sampled or skipped, as noted per row.

## Search strings and sources

**Web search (about 20 queries).** World model with multi-agent LLM workflow or next-agent routing; JEPA with agent trajectories; world model with orchestrator, supervisor or scheduling; latent dynamics of agent traces; value or progress estimation for routing; performance prediction before execution; latent world model for text environments; enterprise workflow world model; model-based RL orchestration; JEPA tool-using agents; counterfactual next state for candidate agents; tool-outcome prediction; agent selection or delegation with a world model; Agentic-JEPA follow-ups; WebDreamer and WMA; MARL world models (MARIE, MAMBA, CoDreamer, DIMA); multi-agent JEPA; MASPRM.

**arXiv listing search, abstract field.**
- `"world model"` with: `"LLM agents" orchestration`, `"multi-agent" LLM routing`, `"web agents"`, `"tool use" agents`, `workflow agents LLM`, `"multi-agent reinforcement learning"`, `orchestrator`, `"agent traces"`, `"multi-agent" LLM failure`, `harness agents`, `scheduling agents LLM`; also `"model routing" "world model"`
- `JEPA` with: `"multi-agent"`, `LLM agents`, `workflow`, `"text-based"`, `"event sequences"`, `routing`, `"tool-using"`, `"tool calls"`, `"code repair"`, `software agents`, `"process" "event logs"`; also `JEPA-Anything`
- `"world models" "language agents"`; `"joint-embedding predictive" agents trajectories`; `"collective state" prediction multi-agent`; `"progress estimation" LLM agents`; `"process reward model" "multi-agent"`; `"model-based" orchestration "LLM" agents dynamics`; `"next-state prediction" agents`; `"future state" "agent selection"`; `"predicted successor" agents`; `"next agent" prediction "multi-agent" LLM`; `"agent routing" predict state`; `"latent" "agent selection" "multi-agent" LLM`; `"latent world model" LLM agent planning text`

**Queries with no results.** `"latent world model" "language agents"`; `"next state" embedding orchestrator LLM agents`; `"predict" "next state" "LLM agents" latent`; `"agent trajectories" "latent dynamics"`; `"multi-agent" LLM "value function" orchestrator state`; `"orchestrat" "world model" LLM`; `JEPA agent traces anomaly`; `"joint-embedding" "language model" agents next action`; `"world model" "multi-agent systems" LLM collaboration predict`.

**Other sources.** arXiv API (the two seeds only), arXiv abstract and HTML pages, Zenodo record API, Semantic Scholar citations, OpenAlex, GitHub, one NeurIPS 2026 listing page.

## Snowballing

| Paper | Backward | Forward (Semantic Scholar) |
|---|---|---|
| kaplowitz2026majepa (seed) | related work and references read | none listed |
| gazzaev2026csjepa (seed) | related work and references read | not obtained, HTTP 429 on every attempt |
| li2026progrouter | related work read | HarnessWeaver, MeterRouter and four others; not opened |
| wang2026guijepa | related work read | two GUI papers; not opened |
| shlomi2026embedplan | related work read | none listed |
| cui2026rsianything | related work read | led to yu2026harnessworld and xu2026code2anything |
| li2026discriminative, li2026procevo | related work read | not queried |

## Seed verification

| Identifier | Title given in the brief | Title found | Status |
|---|---|---|---|
| arXiv:2609.33563 | MA-JEPA: Joint-Embedding World Models for Multi-Agent Reinforcement Learning | same | OK |
| arXiv:2607.28443 | One Future, Every Robot: Label-Efficient Collective-State Prediction with Decentralized JEPA | same | Title OK. Author mismatch: the brief has "Garvilov", arXiv has "Gavrilov" |

A NeurIPS 2026 listing (neurips.cc/virtual/2026/175846) by the MA-JEPA authors carries a different title and claims seven of nine maps; arXiv v3 claims four of eight. Cite the arXiv version explicitly.

## Synthesis

**Settled**

- *Predicting the consequence of each candidate, then choosing, is an established pattern for LLM agents.* It exists in text (gu2024webdreamer, chae2024wma, li2026discriminative), for repairs (zhao2026agentblackbox), for edits to an agent system (yu2026harnessworld) and in latent space (wang2026guijepa, rodrigogines2026agenticjepa).
- *Small learned routers can replace an LLM for choosing the next agent.* wang2025anymac uses a 117M model over sentence embeddings; li2026handoff uses a small MLP on a four-bit status vector. Neither predicts a next state. "A small model instead of an LLM supervisor" is therefore not new.
- *Latent candidate scoring is fast.* wang2026guijepa reports 51.5 to 74 ms per step against 207 ms for its 7B comparator (Table 3). Simulation by an LLM goes the other way: gu2024webdreamer is slower than a reactive agent (Table 2b).
- *Prediction trained only on the observed next state is a weak ranker.* Losses that separate competing candidates help in shlomi2026embedplan (Table 7) and li2026discriminative (Table 1).

**Contested**

- *Whether the predictive objective adds anything.* In wang2026guijepa a randomly initialised predictor does as well as the pretrained one (Fig 4c), and the predictor is worse than copying the current latent (Table 9). In zhao2026agentblackbox the future-prediction loss raises average precision everywhere, but first-choice successes improve clearly on only one of three benchmarks (441 to 456, 42 to 43, 55 to 55; Sec 6). In contrast, gazzaev2026csjepa beats a capacity-matched reconstruction control on state error (Table III), and cui2026rsianything beats a capacity-matched static verifier by 2.83 points, with an interval that starts at 0.17 (Sec 3.1).
- *Whether better predictions give better decisions.* gazzaev2026csjepa finds lower value error without lower plan regret (Sec VII). qian2026foresight and nguyen2026tutorials find that even true future states rarely help an LLM decide, the latter once task guidance is present.
- *Whether scoring intermediate multi-agent states helps.* yazdani2025masprm reports clear gains in search (Table 1); venkataramani2026masprove reports inconsistent gains and high variance (abstract only).
- *Generalisation.* rodrigogines2026agenticjepa solves its training environments and none of the held-out ones, where random choice succeeds on most (Tables 2 and 3). shlomi2026embedplan falls close to chance across domains (Table 5). nair2026enterprise shows learned workflow dynamics degrading when the configuration changes (Fig 3). comi2026gait is an exception: goal conditioning holds up on new task types (Table 1), but on simulated agents.

**Missing**

- No paper found predicts the next workflow-state embedding for each candidate *agent* and routes on it.
- No paper found compares a JEPA router with a supervised router, a value model and random or static routing on the same multi-agent traces.
- No paper found tests a JEPA on business process logs with few labels. math2026desjepa is the nearest: it covers system logs and next-event prediction.
- Routing headroom is rarely reported. In wang2025anymac, replacing learned next-agent choice with a random one costs less than one point on GSM8K (Table 2).

**Consequences for the design**

1. Run the headroom check first: random, static and oracle routing on the chosen tasks. If random is close to learned, H1 is easy to pass and says little, and H2 cannot be tested there.
2. H2 needs these controls: the same network with a random, untrained predictor; copy-current-state; the same encoder with a supervised next-agent head; a scalar progress or value head (li2026progrouter, yazdani2025masprm); a TF-IDF or n-gram encoder; a hand-made status vector (li2026handoff).
3. Add an action-discrimination or ranking loss, and collect some branched runs. Logged traces show only the agent that was chosen.
4. Evaluate H1 with live runs. gonuguntla2026replay shows replay is invalid soon after a changed decision (Table 1); it studied model switching, not agent roles.
5. Report every seed. rodrigogines2026agenticjepa has one degenerate seed in three (Table 5).
6. For H5, compare prediction error with a simple probe. In mammen2026succeed the probe on action representations beats the latent-displacement signal (Table 1). In comi2026gait simple per-task profiles beat the JEPA on familiar tasks (Table 1).
7. A score margin is a workable fallback signal: wang2026guijepa reports AUROC 0.74 to 0.77 and a cascade built on it (App J).

## Answers to the topic questions

**1. Has anyone built a world model over LLM-agent workflows or traces and used it to route, schedule or supervise agents?**
Supervise: yes. comi2026gait trains a JEPA on tool-agent traffic and blocks actions (Sec 3, Table 1), on simulated agents. Route or schedule between agents: none found. The nearest are li2026progrouter (predicts scalar progress per candidate LLM, Sec 2.2), yu2026harnessworld (predicts the effect of editing the agent system, Table 1), zhao2026agentblackbox (ranks repairs, Table 3) and cui2026rsianything (JEPA-derived ranking of candidate actions, Table 2). nourzad2025drwell shares a symbolic world model between LLM agents for role allocation (abstract only).

**2. World models for LLM agents: what exists and how is benefit measured?**
Three forms: LLM simulators that write the next state (gu2024webdreamer, chae2024wma, li2026discriminative), simulators used to train agents (xiao2026webworld, ding2026dynaweb, abstracts only), and latent predictors (wang2026guijepa, shlomi2026embedplan, rodrigogines2026agenticjepa). Benefit is measured by task success against a reactive agent, by candidate-ranking accuracy, by next-state match, and less often by wall clock. Prediction accuracy alone is a poor proxy. Short horizons do best in gu2024webdreamer (Sec 5.1). An oracle-future control is the most informative test (nguyen2026tutorials, Sec 6.3).

**3. MARL world models: what transfers?**
Transfers: conditioning on who acts, the action-discrimination loss and collapse control (kaplowitz2026majepa, Eqs 11 to 14), matched-capacity controls with fresh seeds (gazzaev2026csjepa), masking of invalid actions (deihim2025matwm, abstract only), and reliability measures under limited offline coverage (xiong2026mpil, abstract only).
Does not transfer: training a policy in imagination with a cheap simulator, dense rewards, simultaneous actions, and decentralised execution. Our setting is sequential, centralised, text-based and short of traces. The JEPA advantage is also uneven there: it matches or exceeds the best comparator on four of eight maps (Table 1). ni2026eventworlds shows own-action prediction is poor when others act at the same time (Table 2); one-agent-at-a-time routing avoids part of that problem.

**4. Has anyone predicted the next workflow state in embedding space for orchestration, under any name?**
Not found in that exact form. By name:
- Progress estimation: li2026progrouter, scalar target from state embeddings.
- Value estimation: yazdani2025masprm, over routed transcripts, with a fixed agent order in the main experiments.
- Process credit: li2026procevo, measured after the step, used for training.
- Q-values at handoffs: li2026handoff.
- Next-agent prediction from embeddings: wang2025anymac, no next state.
- Next-state embedding for actions: shlomi2026embedplan and rodrigogines2026agenticjepa, no agents.

## Threats to our novelty

- **High.** The mechanism is published. rodrigogines2026agenticjepa has the same scoring rule for text actions, wang2026guijepa has the fast candidate scorer with a margin cascade, shlomi2026embedplan has the light transition over frozen text embeddings. Our claim can only be the application to agent routing and the controlled comparison.
- **High.** wang2025anymac and li2026handoff already do LLM-free next-agent selection.
- **Medium.** li2026progrouter could be extended from LLMs to agent roles with little work.
- **Medium.** comi2026gait covers JEPA prediction for detecting misbehaving agents, which overlaps H5.
- **Medium.** math2026desjepa covers JEPA on event sequences, which overlaps H3.
- **Medium.** cui2026rsianything has a released JEPA toolkit and lists workflow revision as an update target.

A defensible contribution is a careful test, including a negative result, of whether next-state prediction helps agent routing beyond a supervised or value-based router.

## Limits of this search

- "None found" rests on the queries above. Work under other vocabulary, in closed systems or posted in the last weeks may be missed.
- The arXiv API returned HTTP 429 after the seeds were resolved. All other arXiv metadata came from abstract pages and is marked `publisher_page`.
- Forward citations of gazzaev2026csjepa were not obtained. Six forward citations of li2026progrouter were not opened; at least one (MeterRouter, arXiv:2611.34327) concerns routing by its title and should be checked by the routing reviewer.
- Venues are as stated on arXiv pages, not checked against proceedings.
- Several key papers are recent preprints without peer review, some by single authors. No result was reproduced and no downloaded code was run.
- Values for Fig 3 of nair2026enterprise were read from the figure and are approximate.
