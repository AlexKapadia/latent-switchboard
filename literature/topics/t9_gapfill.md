# t9 gap-filling pass

Date: 2026-12-27. Purpose: try to break five "none found" claims. The CSV holds 45 new rows, 11 of them marked `full`. Here `full` means methods, main results and tables were read; appendices were not always read. Papers already covered in t1 to t8 are discussed here but not given new rows.

## 1. Verdicts

| Claim | Verdict | Short reason |
|---|---|---|
| (a) No routing between LLM agents from a predicted next-state embedding | STANDS, narrowly | No paper found does this. The same mechanism is now used to choose tool and GUI actions, and one close paper (ReLay) could not be read. |
| (b) No JEPA or future-latent objective on business process event logs | BROKEN as worded | SupplyChain-JEPA pretrains on BPI Challenge 2019 and evaluates on the Cargo 2000 process log. |
| (c) No comparison of latent prediction, masked modelling, supervised training and boosted trees on the same agent-routing data | STANDS | Partial comparisons exist only on other data. |
| (d) No outcome-prediction transfer from BPI 2012 to BPI 2017 | STANDS, unconfirmed | None found, but two directly relevant works could not be read. |
| (e) No public large dataset of correct next-agent labels with executed success | WEAKENED | Such labels have been built at scale, but no public release was found. |

### (a) STANDS, narrowly

- `enterprisejepa2026` predicts the latent of the next tool observation and ranks candidate tool plans in enterprise workflows. It serves one agent and does not choose which agent acts. Only the abstract and the public repository documents were read.
- `adarsh2026erpjepa` picks GUI actions in ERP software by predicted latent distance (Table 4). The spread over three training runs is very large (68.9 +/- 23.1).
- `fold2026` and `latentcua2026` do latent look-ahead for tool calls and GUI actions. Abstracts only.
- `wmoe202611015` routes among robot skill experts with a latent world model. Abstract only.
- `relay2026` selects the next agent and uses latent signals. Its abstract describes no predicted next-state embedding. **Read it by hand before publishing claim (a).**
- `cui2026rsianything` and `zhang2026lgwm` (t5) remain close neighbours. They were not re-read in this pass.

Safe wording: "We found no work that chooses which LLM agent acts next from a predicted next-state embedding; related work applies latent prediction to the tool or GUI actions of a single agent."

Two warnings for the design:

- `choudhary2026leanjepa`: better one-step latent ranking did not help long-horizon search (282.3 of 987 theorems solved against 308 for the plain proposer order, Table 2).
- `wu202628350` (t4, results now read): when logs hold one action per state, the effect of the action is not identified (Proposition 1). Routing logs normally record one agent per state, so forked runs from the same state may be needed.

### (b) BROKEN as worded

- `zhang2026supplychainjepa` uses latent targets from an EMA encoder, masks remaining milestones and predicts 1, 2, 4 and 8 periods ahead. BPI Challenge 2019 is one of ten pretraining sources (Section 2.1, Table 2). Shipment risk is ranked on Cargo 2000 (Section 3, Table 3). Results are mixed: better than the baseline on one cohort (AUPRC 0.4122 against 0.3862) and worse on the other (0.4774 against 0.4966).
- `sejepaevents2026` applies masked latent prediction to four public structured-event benchmarks. The abstract does not name them.
- `vanstraten2025siamsa` (t6) already used a BYOL-style objective on BPI logs.

Safe wording: "We found no JEPA evaluation on BPI Challenge 2012 or 2017, or on the standard next-activity and outcome tasks." This depends on `sejepaevents2026` being checked.

### (c) STANDS

- `adarsh2026erpjepa` compares latent and value objectives in one network, with no masked arm, no boosted trees and no routing.
- `relvas2026tbs` compares masked and contrastive pretraining with LightGBM on financial event sequences. A text search found no latent-prediction arm.
- `reddy202616795` and `gupta202629528` (already in the review) are partial objective comparisons on other data.

### (d) STANDS, unconfirmed

- `vanluijken2024transfer` (t6): BPI 2012 and BPI 2017 are both targets, never source and target of each other. Sources are Helpdesk and Road Traffic Fines, and the task is suffix prediction (Table 3).
- `iman2024remaining`: BPI 2012 is a source, for remaining time, with Helpdesk and BPIC2020t as targets (Table 2). Transfer hurt on BPIC2020t.
- `weinzierl2025transfer` (t6) uses IT service logs. A text search of `spaeh2026fep` (t6) found no mention of BPI 2012 or 2017; its task is next-event prediction.
- **Unread:** a 2022 Hasselt University master thesis by Beloshitskiy, "Transferring Learned Representations for Process Outcome Prediction with Transformer-Based Models" (handle 1942/38433). It was seen only in search results. The library server has closed access to external users, so its logs are unknown. It has no CSV row because no page of it was opened.
- **Unread:** `chatziminas2026transfer` (t6). The EconPapers abstract describes multi-log transfer but names no logs.
- **Unread:** `chen2022bert` (t6), paywalled.

Do not publish (d) as a flat "none exists" until the thesis has been read.

### (e) WEAKENED

- `cai2026mata`: 90,854 state-to-next-agent pairs from trajectory trees scored by the task metric (Section 3.4). The repository README lists the dataset as not yet released, and a Hugging Face name search found nothing. Three agents, visual reasoning.
- `halo202621740`: about 12,000 to 15,000 state-agent pairs from verified planning runs (Section 4.2). No release statement found.
- `treecredit202602291`: all admissible next operators expanded from the same state and credited by final correctness. No release statement found.
- `sqlconductor202623537` and `rlmas2026` use search or branching to the same end.
- `routeanything202605275` has a large scored matrix, but over whole-task candidates.

Safe wording: "Outcome-scored next-agent labels have been built at scale, but we found no public release."

## 2. Listed items: one line each

| Item | Verdict |
|---|---|
| 2611.07495 IAPO (`liu2026iapo`, t5) | Learned choice of next role or stop from task embedding and flags; no latent prediction. Average 73.9 against 63.2 for the best baseline (Table 1). |
| 2610.07556 DeOrch | Trained planner plus probe-based matcher; no latent prediction. |
| 2610.13144 Competence-aware orchestration | Query-level role and graph choice; no latent prediction. |
| 2608.04588 E3-Orch | RL-trained LLM orchestrator; no latent prediction. |
| 2606.11440 InfraMind | Load-aware orchestration; no latent prediction. |
| 2605.14483 Collator | LLM-written graph with counterfactual RL; no latent prediction. |
| 2607.10836 GRADE | Small MLP gates at query level; no latent prediction. |
| 2509.05651 Orchestrator | Hand-made free-energy score; not learned; no latent prediction. |
| 2610.11942 LGWM (`zhang2026lgwm`, t5) | Already read in t5; not re-read. |
| 2610.13912 RSI-Anything (`cui2026rsianything`, t5) | Already read in t5; JEPA world models rank candidate actions, not agents. |
| 2611.28350 Fork-JEPA (`wu202628350`, t4) | Visual control only; its identification argument matters for routing logs. |

## 3. Forward citations

OpenAlex and Semantic Scholar overlap; together they gave 433 distinct titles. All were screened by title, except that papers citing only 2503.13657 were first filtered by keyword (routing, orchestration, agent selection, latent, JEPA, world model, handoff, delegation, next).

| Cited paper (arXiv) | OpenAlex retrieved | Semantic Scholar retrieved | Note |
|---|---|---|---|
| 2602.00966 | 9 | 4 |  |
| 2602.19672 | 35 | 28 |  |
| 2608.00030 | 1 | 1 |  |
| 2611.34327 | 0 | 0 |  |
| 2510.26585 | 37 | not retrieved | Semantic Scholar returned no usable result |
| 2512.11426 | 14 | 8 |  |
| 2601.02695 | 26 | 25 |  |
| 2602.03786 | 73 | 55 |  |
| 2512.04388 | 43 | 36 |  |
| 2503.13657 | 200 | not retrieved | OpenAlex reports 1,734; only 200 retrieved before HTTP 401 |
| 2511.02200 | 9 | not retrieved |  |
| 2602.16429 | 4 | not retrieved |  |
| 2611.32365 | 0 | not retrieved |  |
| 2610.36877 | 1 | not retrieved |  |

No citing paper broke a claim. The useful finds were `treecredit202602291` and `sqlconductor202623537`, both for (e). IAPO, DeOrch and Collator also appeared.

## 4. arXiv queries

133 queries. "Returned" is the number retrieved and screened by title; where it is below "hits", the rest were not screened in that query. Two later page requests are not in the table: results 101 to 189 of the title search for JEPA from September to December 2026 (89 returned, so all 189 were screened), and results 101 to 200 of `"world model" AND routing` (100 of the last 102 returned).

| Query | Hits | Returned |
|---|---|---|
| `all:JEPA AND all:agent` | 69 | 69 |
| `all:JEPA AND all:"multi-agent"` | 7 | 7 |
| `all:JEPA AND all:routing` | 33 | 33 |
| `all:JEPA AND all:orchestration` | 1 | 1 |
| `all:JEPA AND all:tool` | 17 | 17 |
| `all:JEPA AND all:workflow` | 13 | 13 |
| `all:JEPA AND all:trajectory AND all:"language model"` | 17 | 17 |
| `all:JEPA AND all:"event log"` | 1 | 1 |
| `all:JEPA AND all:"process mining"` | 0 | 0 |
| `all:JEPA AND all:"predictive process monitoring"` | 0 | 0 |
| `all:JEPA AND all:"event sequence"` | 1 | 1 |
| `all:JEPA AND all:"event sequences"` | 1 | 1 |
| `all:JEPA AND all:logs` | 22 | 22 |
| `all:"joint-embedding predictive" AND all:agent` | 36 | 36 |
| `all:"joint-embedding predictive" AND all:"language model"` | 45 | 45 |
| `all:"joint embedding predictive" AND all:event` | 16 | 16 |
| `all:"world model" AND all:orchestration` | 38 | 38 |
| `all:"world model" AND all:routing` | 202 | 100 |
| `all:"world model" AND all:"agent selection"` | 3 | 3 |
| `all:"world model" AND all:"multi-agent" AND all:LLM` | 30 | 30 |
| `all:"world models" AND all:orchestrator` | 39 | 39 |
| `all:latent AND all:"next agent"` | 0 | 0 |
| `all:latent AND all:"agent selection"` | 5 | 5 |
| `all:latent AND all:router AND all:agent` | 13 | 13 |
| `all:latent AND all:orchestrator` | 88 | 88 |
| `all:embedding AND all:"next agent"` | 1 | 1 |
| `all:"next-state" AND all:orchestration` | 1 | 1 |
| `all:"next-state" AND all:"multi-agent" AND all:LLM` | 1 | 1 |
| `all:"state prediction" AND all:orchestration` | 4 | 4 |
| `all:"state prediction" AND all:"multi-agent" AND all:LLM` | 1 | 1 |
| `all:"next-state prediction" AND all:"language model"` | 15 | 15 |
| `all:"latent dynamics" AND all:"multi-agent" AND all:LLM` | 2 | 2 |
| `all:"latent world model" AND all:"language model" AND all:agent` | 5 | 5 |
| `all:"latent state" AND all:routing AND all:agent AND all:LLM` | 1 | 1 |
| `all:"predictive process monitoring"` | 86 | 86 |
| `all:"process mining" AND all:"self-supervised"` | 1 | 1 |
| `all:"process mining" AND all:"foundation model"` | 4 | 4 |
| `all:"event log" AND all:pretraining` | 6 | 6 |
| `all:"event log" AND all:"pre-training"` | 4 | 4 |
| `all:"event logs" AND all:"self-supervised"` | 4 | 4 |
| `all:"event logs" AND all:"transfer learning"` | 1 | 1 |
| `all:"event logs" AND all:"representation learning"` | 3 | 3 |
| `all:"BPI Challenge"` | 7 | 7 |
| `all:BPIC` | 16 | 16 |
| `all:"process outcome prediction"` | 4 | 4 |
| `all:"business process" AND all:"world model"` | 1 | 1 |
| `all:"business process" AND all:latent` | 6 | 6 |
| `all:"next activity prediction"` | 28 | 28 |
| `all:"learned orchestrator"` | 18 | 18 |
| `all:supervisor AND all:"multi-agent" AND all:LLM AND all:overhead` | 0 | 0 |
| `all:supervisor AND all:"multi-agent" AND all:LLM AND all:latency` | 2 | 2 |
| `all:"next speaker" AND all:LLM` | 5 | 5 |
| `all:"speaker selection" AND all:"multi-agent"` | 2 | 2 |
| `all:"agent routing" AND all:LLM` | 39 | 39 |
| `all:"agent selection" AND all:LLM` | 102 | 100 |
| `all:"learned routing" AND all:agents` | 27 | 27 |
| `all:router AND all:"multi-agent" AND all:"small language model"` | 5 | 5 |
| `all:"orchestration" AND all:"gradient-boosted"` | 8 | 8 |
| `all:"agent traces" AND all:"next-step"` | 1 | 1 |
| `all:"agent trajectories" AND all:"self-supervised"` | 9 | 9 |
| `all:"agent trajectories" AND all:"representation learning"` | 4 | 4 |
| `all:"optimal path" AND all:"multi-agent" AND all:routing AND all:benchmark` | 3 | 3 |
| `all:"ground-truth" AND all:"agent routing"` | 0 | 0 |
| `all:"routing" AND all:dataset AND all:"next agent"` | 0 | 0 |
| `all:"handoff" AND all:"multi-agent" AND all:LLM` | 52 | 52 |
| `ti:JEPA AND submittedDate:[202609010000 TO 202612312359]` | 189 | 100 |
| `all:"next-latent" AND all:agents` | 4 | 4 |
| `all:"future latent" AND all:"LLM agents"` | 1 | 1 |
| `all:"latent prediction" AND all:"LLM agents"` | 1 | 1 |
| `all:"predictive representation" AND all:"LLM agents"` | 1 | 1 |
| `all:"world model" AND all:"LLM agents" AND all:"action selection"` | 5 | 5 |
| `all:"world model" AND all:"tool selection"` | 1 | 1 |
| `all:"world model" AND all:"agent orchestration"` | 3 | 3 |
| `all:"world model" AND all:"multi-agent systems" AND all:delegation` | 0 | 0 |
| `all:"world model" AND all:scheduler AND all:agents AND all:LLM` | 5 | 5 |
| `all:"workflow state" AND all:embedding AND all:agent` | 1 | 1 |
| `all:"agentic workflow" AND all:"world model"` | 6 | 6 |
| `all:"enterprise" AND all:"world model" AND all:workflow` | 4 | 4 |
| `all:"multi-agent" AND all:"state-aware" AND all:routing` | 4 | 4 |
| `all:"non-generative" AND all:agent AND all:decision` | 9 | 9 |
| `all:"orchestrator" AND all:"without an LLM"` | 7 | 7 |
| `all:"orchestration" AND all:"self-supervised" AND all:"multi-agent" AND all:LLM` | 0 | 0 |
| `all:"orchestration" AND all:"contrastive" AND all:"multi-agent" AND all:LLM` | 14 | 14 |
| `all:"masked modeling" AND all:"agent" AND all:trajectories AND all:LLM` | 0 | 0 |
| `all:"XGBoost" AND all:"LLM" AND all:"agent" AND all:routing` | 2 | 2 |
| `all:"gradient boosting" AND all:"agent" AND all:routing AND all:LLM` | 1 | 1 |
| `all:"process mining" AND all:"LLM agents"` | 0 | 0 |
| `all:"process mining" AND all:"multi-agent" AND all:LLM` | 3 | 3 |
| `all:"event log" AND all:"foundation model"` | 9 | 9 |
| `all:"event log" AND all:"transfer"` | 16 | 16 |
| `all:"predictive process monitoring" AND all:transfer` | 3 | 3 |
| `all:"predictive process monitoring" AND all:"foundation model"` | 5 | 5 |
| `all:"predictive business process monitoring"` | 24 | 24 |
| `all:"business process" AND all:"representation learning"` | 2 | 2 |
| `all:"business process" AND all:"foundation model"` | 9 | 9 |
| `all:"business process" AND all:"self-supervised"` | 5 | 5 |
| `all:"event sequences" AND all:"latent" AND all:"self-supervised"` | 1 | 1 |
| `all:"event sequences" AND all:"joint-embedding"` | 1 | 1 |
| `all:"event sequence" AND all:"foundation model"` | 17 | 17 |
| `all:"loan application" AND all:"event log"` | 4 | 4 |
| `all:"multi-agent" AND all:"traces" AND all:dataset AND all:LLM AND all:success` | 4 | 4 |
| `all:"routing" AND all:"multi-agent" AND all:benchmark AND all:LLM AND all:"ground truth"` | 2 | 2 |
| `all:"oracle" AND all:"agent selection" AND all:benchmark` | 2 | 2 |
| `all:JEPA AND all:enterprise` | 2 | 2 |
| `all:JEPA AND all:"tabular"` | 8 | 8 |
| `all:JEPA AND all:"language model" AND all:agents` | 5 | 5 |
| `all:JEPA AND all:"process monitoring"` | 0 | 0 |
| `all:JEPA AND all:transaction` | 0 | 0 |
| `all:"latent world model" AND all:"tool"` | 2 | 2 |
| `all:"latent world model" AND all:enterprise` | 1 | 1 |
| `all:"latent world model" AND all:"multi-agent"` | 4 | 4 |
| `all:"world model" AND all:"LLM-based multi-agent"` | 2 | 2 |
| `all:"dynamics model" AND all:"LLM agents" AND all:latent` | 0 | 0 |
| `all:"future state" AND all:embedding AND all:"LLM agents"` | 0 | 0 |
| `all:"predicted latent" AND all:agent AND all:LLM` | 3 | 3 |
| `all:"successor" AND all:representation AND all:"LLM agents"` | 0 | 0 |
| `all:"transition model" AND all:"multi-agent" AND all:LLM AND all:workflow` | 0 | 0 |
| `all:"value function" AND all:"agent selection" AND all:LLM` | 0 | 0 |
| `all:"trajectory tree" AND all:agent AND all:orchestrator` | 0 | 0 |
| `all:"next agent" AND all:LLM` | 8 | 8 |
| `all:"which agent" AND all:LLM AND all:routing` | 9 | 9 |
| `all:"agent routing" AND all:dataset` | 8 | 8 |
| `all:"routing dataset" AND all:agent` | 2 | 2 |
| `all:"counterfactual" AND all:"multi-agent" AND all:LLM AND all:routing` | 2 | 2 |
| `all:"supervisor" AND all:"multi-agent" AND all:"small language models"` | 1 | 1 |
| `all:"orchestration overhead" AND all:agent` | 12 | 12 |
| `all:"coordination overhead" AND all:"multi-agent" AND all:LLM` | 9 | 9 |
| `all:"outcome prediction" AND all:"event log"` | 7 | 7 |
| `all:"outcome prediction" AND all:"business process"` | 7 | 7 |
| `all:"cross-log"` | 16 | 16 |
| `all:"event logs" AND all:"in-context" AND all:foundation` | 9 | 9 |
| `all:"process mining" AND all:"embedding" AND all:pretrained` | 0 | 0 |
| `all:"BYOL" AND all:"event"` | 1 | 1 |

## 5. OpenReview queries

The search is fuzzy, so the hit counts mean little. Only the first 50 results per query were returned.

| Query | Reported hits | Returned |
|---|---|---|
| `JEPA LLM agents routing` | 10000 | 50 |
| `JEPA multi-agent orchestration` | 10000 | 50 |
| `JEPA language agent world model` | 10000 | 50 |
| `latent world model LLM agent orchestration` | 10000 | 50 |
| `world model agent routing multi-agent LLM` | 10000 | 50 |
| `next-state embedding agent selection` | 10000 | 50 |
| `predict next agent multi-agent system latent` | 10000 | 50 |
| `learned router multi-agent LLM next agent` | 10000 | 50 |
| `joint-embedding predictive event sequences` | 8751 | 50 |
| `predictive process monitoring` | 6157 | 50 |
| `business process event log` | 6095 | 50 |
| `orchestrator without LLM lightweight policy agent selection` | 10000 | 50 |
| `agent action embedding world model tool-use latent planning enterprise` | 10000 | 50 |
| `JEPA tool use agents` | 10000 | 50 |
| `JEPA agent trajectories failure prediction` | 10000 | 50 |
| `predict next latent state LLM agent trajectory` | 10000 | 50 |
| `latent prediction agent selection supervisor` | 10000 | 50 |
| `event log process mining self-supervised` | 10000 | 50 |
| `BPI Challenge` | 2516 | 50 |
| `workflow next activity prediction transformer` | 10000 | 50 |
| `JEPA tabular transactions event data` | 10000 | 50 |
| `non-generative routing agents small encoder` | 10000 | 50 |
| `counterfactual routing labels next agent dataset` | 10000 | 50 |
| `oracle next agent dataset multi-agent routing` | 10000 | 50 |

## 6. Limits

- OpenReview PDFs returned 403, so all ICLR 2027 submissions were read as abstracts only.
- Hasselt, ScienceDirect and Springer full texts could not be opened.
- Citations of 2503.13657 are mostly unscreened, and Semantic Scholar was not completed for five papers and failed for one because of rate limits.
- arXiv search covers titles and abstracts. A paper that uses a BPI log only in its body would be missed. SupplyChain-JEPA shows this can happen.
- "No release found" rests on the paper text and, for MATA, its README and a Hugging Face search. Authors were not contacted.
- The ERP-JEPA GitHub repository named in the paper returned 404; its dataset card was reachable.
