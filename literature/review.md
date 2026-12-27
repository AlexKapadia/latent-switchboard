# Literature review

Date: 27 December 2026. Names in backticks are keys in matrix.csv. Where one paper has several keys, we use the first. The corrections in corrections.csv have been applied and override the topic write-ups. "Abstract only" marks papers whose full text we did not use. "Our own count" marks figures the reviewers computed from public files. "Our inference" marks steps that no paper makes.

## 1. Scope and method

**Who searched.** Eight LLM reviewers each covered one topic. A ninth made a gap-filling pass aimed at five "none found" claims. A separate LLM agent spot-checked results against the source papers.

**Where.** The sources were arXiv, general web search, Semantic Scholar, OpenAlex, OpenReview, ACL Anthology, Crossref, GitHub, Hugging Face and publisher sites. Not every reviewer used every source. The date range was 2019 to 27 December 2026, plus older foundational work.

**Counts.** The matrix holds 514 unique records. Of these, 204 were read in full, 310 by abstract, and 20 were excluded after screening. One work (LAMaS) has two records because it has two arXiv entries. Fifty records were found by more than one reviewer, so the topic rows below add up to 570.

| Topic | Records | Read in full | Excluded |
|---|---|---|---|
| Learned routing and orchestration | 85 | 35 | 2 |
| Routing benchmarks and testbeds | 67 | 38 | 3 |
| Latent communication | 70 | 25 | 2 |
| JEPA and latent world models | 61 | 35 | 1 |
| Multi-agent and LLM-agent world models | 66 | 27 | 4 |
| Process monitoring and event sequences | 49 | 25 | 1 |
| Traces and failure analysis | 59 | 22 | 2 |
| Evaluation methodology | 68 | 34 | 2 |
| Gap-filling pass | 45 | 11 | 3 |

A record counts as read in full if any reviewer read it in full, so some rows exceed the reviewer's own count.

| Year | 2020 and earlier | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| Records | 11 | 8 | 9 | 10 | 30 | 88 | 358 |

**Verification.** A script resolved every identifier again. All 550 identifier-bearing rows matched the registry, counted before merging. Another 20 rows have no such identifier. One seed was listed under the wrong owner: Switchyard is an NVIDIA project, not a LangChain one (`switchyard`). One seed paper could not be opened (`lecun2022path`).

**Spot check.** Of 20 key items chosen by importance, 15 were confirmed, 3 had minor faults and 2 were wrong. Of 20 items drawn at random, 18 were confirmed and 2 had minor faults. No checked headline number was wrong. Both errors were in our interpretation of a paper. The material error rate in the random sample was 0 of 20, with an exact 95% interval of 0% to 17%.

**Limits.**

- Screening was done by LLM agents, one per topic, with no second screener.
- arXiv keyword search was rate-limited in the first pass. The gap-filling pass ran 133 arXiv queries, aimed at the five claims only.
- arXiv is the recorded venue for about 70% of records. Many are 2026 preprints without peer review.
- "Read in full" often means the main sections, not every appendix.
- OpenReview PDFs and several publisher texts could not be opened (Section 5).
- We ran no code and reproduced no result.
- "We found no" describes these searches. It is not proof of absence.

## 2. Findings by topic

### 2.1 Learned routing and orchestration

**Settled**

Small components can choose the next agent from the current state.

- STRMAC embeds the state and matches it to agent vectors at each step (`wang2025strmac`, Eqs 3.1 to 3.3).
- AnyMAC uses a 117M transformer over sentence embeddings (`wang2025anymac`).
- Trinity reads the hidden state of a 0.6B model every turn (`xu2025trinity`, Section 3).
- Gated-Memory Routing picks a role and then an LLM from a learned memory (`rajib2026gated`, Table 1).
- IC-Q uses a small network on a four-bit status vector (`li2026handoff`, Section 5.2).

Such decisions are fast. Reported times are 11.9 ms on an H200 (`jiang2026ceramoa`, Table 6), under 100 ms (`guan2026symphony`, Section 4.4) and 120 ms (`kondapalli2026slm`, Table 6).

TabAgent needs care. Its 2.7 ms is the time to shortlist tools, not to route (`levy2026tabagent`, Section 5). Its live test on 24 tasks replaced only a tool shortlister. Its sub-agent routing was scored offline (`levy2026tabagent`, Table 1). It is not evidence of a live routing replacement.

**Contested**

*Whether learned routing beats trivial policies.*

- Always calling the strongest agent scores 0.859, above every learned router in one test (`critiqueroute2026`, Table 1, System 1).
- KNN, MLP and BERT routers score 24.7 to 26.5, below always-largest at 33.8 (`wang2026skillorchestra`, Table 1).
- On HumanEval Plus, always using one 35B model gives 97.1% against 93.0% for ProgRouter (`li2026progrouter`, Table 1). That setting exceeds the paper's energy budget.
- TabAgent's sub-agent routing leads the best fixed default by 2.3 points, with an interval of -0.5 to +5.1 (`levy2026tabagent`, Appendix M).
- With retries, random delegation succeeds as often as learned delegation, 96.46% against 96.65% (`rederef2026`, Table 1). The tasks are synthetic, the judge is an LLM, and success is saturated.
- One fixed agent beats STRMAC with one backbone, 56.1 against 55.3 (`wang2025strmac`, Tables 5 and 1). The router beats that agent with the other two backbones.
- In favour of routing, Symphony-Coord scores 86 against 52 for random and 48 for round-robin, on 100 items (`guan2026symphony`, Table 2).
- Trinity averages 70.44 against 65.95 for GPT-5 alone (`xu2025trinity`, Table 2).

*Whether agent choice matters as much as LLM choice.* On GSM-Hard, random roles cost 2.2 points and random LLMs cost 14.0 (`rajib2026gated`, Table 2). A second reviewer recorded a role cost of 2 to 4 points across datasets from the same table. Random next-agent choice costs AnyMAC less than one point on GSM8K (`wang2025anymac`, Table 2).

*Whether routing is a large share of the run.* On one task, control decisions took 42.5% of cost, 66.5% of input tokens and 19.4% of elapsed time (`controlflowtax2026`, Section 1). These shares include completion checks and use hosted models. Replacing the LLM chooser cut time by 33.2% on that task and by 12.9 to 14.4% on three others (`controlflowtax2026`, Table 4, Section 5.7). The first task ran serially and the others concurrently, so the cuts are not directly comparable. The replacement is a proprietary model of undisclosed size. It is not evidence for small open classifiers.

**Missing**

- We found no work that chooses which LLM agent acts next from a predicted next-state embedding. The search covered nine topics, 133 arXiv queries and 24 OpenReview queries. Related work applies latent prediction to the tool or GUI actions of one agent (`enterprisejepa2026`, abstract only; `adarsh2026erpjepa`, Table 4). ReLay selects agents with latent signals and could not be read (`relay2026`, abstract only).
- We found no comparison of latent prediction, masked modelling, supervised training and boosted trees on the same agent-routing data.
- Among the routing papers read in full by the routing reviewer, only `guan2026symphony` includes random, round-robin and static policies together.

**What this means for our study.** Replacing an LLM router with a small model is not new. The open question is whether the JEPA objective adds anything over simpler learned routers. Boosted trees on engineered trace features are a required baseline. In TabAgent those features carried the signal, while raw text or embeddings alone collapsed (`levy2026tabagent`).

### 2.2 Routing benchmarks and testbeds

Most of this evidence is about choosing an LLM for a query. Transfer to choosing agents is an assumption.

**Settled**

Simple baselines are strong. kNN scores 76.95 against 77.01 for the best of the averaged routers (`lu2026routingplateau`, Table 1). That paper tested 21 routers, but the averages cover 20. A clustering method with no neural training leads another benchmark at 71.94 (`li2026llmrouterbench`, Table 11).

All routers sit far below a per-query oracle (`li2026llmrouterbench`, Table 11; `lu2025routerarena`, Section 6.2). Part of that gap is luck. An oracle built from single runs overstates the ceiling by 0.371 to 5.100 points (`chen2026routingoracle`, Table 8).

Router accuracy can mislead. Trained routers reached 79.27 to 79.40% where the majority class gives 79.3% (`garg2026unsolvability`, Tables 14 and 15). Random features and shuffled labels did as well.

**Contested**

*Whether routing beats a fixed or cost-matched choice.*

- Commercial routers score 1.0 to 10.5 points below a random mixture of equal cost (`wang2026misguided`, Table 1). Against an older model pair, the range for some routers is +0.4 to -8.0 (Table 6). None is significantly better in either table.
- No learned router beats static selection on unseen task groups (`fievet2026whyhard`, Table 6). There were few independent groups.
- A task-type table recovers 21 of 29 recoverable questions (`lee2026tasktype`, Section 4.1). It was fitted on the same items.
- In favour of routing, one trained router solves 75 of 100 tasks for $25.66, against 74 for $54.73 with a fixed strong model (`yang2026twinrouterbench`, Table 2; two repositories).

*Whether deciding later helps.* Later handoff showed no established benefit from a 35B starting model on two benchmarks (`handoffcurves2026`, Section 5.1). From an 8B start on BFCL it added 4.7 points at one cost weight, which the authors offer as a hypothesis.

*Whether a supervised team helps.* On WorkBench, a centralised team scored 0.621, a single agent 0.629 and a decentralised team 0.664 (`kim2025scalingagents`, WorkBench results). The models were hosted.

**Missing**

- Outcome-scored next-agent labels have been built at scale, but we found no public release. MATA has 90,854 state-to-next-agent pairs, for three agents (`cai2026mata`, Section 3.4). Another study has about 12,000 to 15,000 pairs (`halo202621740`, Section 4.2). The release check used paper texts and, for MATA, its README and one Hugging Face search.
- We found no published WorkBench score for a model of 14B parameters or fewer.

**What this means for our study.** The benchmark reviewer recommends WorkBench first.

- It has 690 tasks from 69 templates, an MIT licence and scoring by final database state (`styles2024workbench`, Table 3, Section 3.4). It has no LLM judge.
- Its corrected 2026 version reports 70.7% for Qwen3.5 and 38.3% for Mistral Small 4 (`styles2026workbenchrevisited`, Table 1). That scoring cannot grade questions that leave the database unchanged.
- By our own count, 122 of the 690 tasks need no action, so doing nothing scores about 18%.

BFCL multi-turn is the second choice (`patil2025bfcl`, abstract only). Its project leaderboard file gives Qwen3-8B 41.75% and Llama-3.1-8B 11.12%. Its 800 items are four variants of 200 conversations. We ran neither benchmark. A pilot must first show that agent choice changes success at all.

### 2.3 Latent communication

**Settled**

Latent communication and routing are different problems. The first changes the message between agents. The second sets who acts. LatentMAS keeps a fixed order (`zou2025latentmas`), and a survey limits itself to the channel (`liu2026beyondtokens`, Section 3.1).

Passing hidden states needs access to model internals (`ramesh2025activations`, Section 5).

Latent channels save time against text-based teams. LatentMAS cuts tokens by 70.8% and 83.7% (`zou2025latentmas`, Section 4.1). An independent benchmark with a 1.7B model found it faster but far less accurate, 33.33 against 67.85 (`tao2026latentcommbench`, Table 2). Against a single agent the saving can reverse, at 512 s against 369 s on one task (`zou2025latentmas`, Table 1).

**Contested**

*Whether training-free latent channels carry content.* Removing the LatentMAS cache changes accuracy by 0.00 (`zeng2026lossless`, Table 3). Prompts alone beat LatentMAS on average (`yang2026latentlens`, Table 3). Swapping in another example's cache matters little unless the sender holds private information (`cheng2026causalaudit`, Table 2). A second audit reports mixed effects (`zhang2026latentaudit`, abstract and introduction only).

*Whether several agents beat one.* A single agent with equal compute scores 0.789 on AIME against 0.722 for a text team (`zeng2026lossless`, Table 2). One conversation that plays every role gives similar accuracy on most tasks at equal or lower cost (`xu2026oneflow`, Tables 1 and 2). That paper was read selectively.

**Missing**

A keyword check of seven routing papers read in full found no test that swaps in another task's state. Such a test would show whether a router uses its state. This reviewer also reported no measurement of a supervisor's share of a run. Two other reviewers found such measurements (`controlflowtax2026`, Section 1; `hao2026bigmas`, Section IV-E), so we do not repeat that claim.

**What this means for our study.** Our router should read text traces with its own encoder, so that the agents stay black boxes. We should add a mismatched-state control and a single agent that plays all roles. Whitening of frozen embeddings deserves a test. In one study it was worth 17.2 points, but it hurt a sentence-embedding model on another dataset (`ratnakar2026latentgate`, Table 4, Section 6.2).

### 2.4 JEPA and latent world models

**Settled**

The core mechanism is published. Agentic-JEPA predicts a next-state embedding for each valid text action and takes the one closest to the goal (`rodrigogines2026agenticjepa`, Eq. 3; not peer reviewed). GUI-JEPA produces one latent per candidate GUI action and picks by score (`wang2026guijepa`, Eq. 2). LR-JEPA plans over textual actions with a small model (`laitenberger202635332`). That paper states it appears at ICLR 2027. We did not confirm this on OpenReview.

Goal distance is not guaranteed to rank actions correctly, even with a perfect predictor (`laitenberger202635332`, Proposition 1). It still beat random choice in that paper, .52 against .36 in one setting (Table 3). Squared-error prediction returns the conditional mean, which is a poor target when several next states are plausible (`dinh202623531`).

**Contested**

*Whether latent prediction beats masked modelling on discrete data.*

- On clinical event sequences, masked modelling beats every JEPA variant on four of four tasks (`gupta202629528`, Table 1). The best JEPA trails by 0.8 to 1.7 AUROC points. Only mean pooling was probed.
- A text JEPA scores at chance level (`dinh202623531`, Table 2).
- A joint objective about equals masked modelling on SST-2 with mean pooling, 0.617 against 0.618, and trails on MRPC (`boukhari202605173`, Tables 7 and 8). With max pooling the joint objective wins on both.
- HEPA is best on 10 of 14 time-series benchmarks with full labels, and on 6 of 14 with 10% of labels (`petersen2026hepa`, main results table). One reviewer recorded only the first figure.
- DES-JEPA trails the best fully trained models on four small-vocabulary sets (`math202638445`, Table 1; workshop paper).

*Whether pretraining the predictor matters.*

- In GUI-JEPA a randomly initialised predictor matches the pretrained one, 82.6 against 82.8 and 57.0 against 56.1 (`wang2026guijepa`, Table 8). Replacing the predictor with an identity map costs 14 to 20 points. So the predictor matters, and its pretraining does not.
- In HEPA the two differ by at most 0.003 (`petersen2026hepa`, Appendix I.2).
- In a market study a shuffled target beats the aligned one, +10.4% against +3.0% (`reddy202616795`, Tables 1 and 2; one domain, three seeds).

*Whether it generalises.* Agentic-JEPA solves 100% of training environments and 0% of unseen ones, for one seed. Over three seeds the means are 70% and 4.8% (`rodrigogines2026agenticjepa`, Table 5).

*Whether SIGReg prevents collapse.* It was unstable and collapsed in preliminary clinical runs (`gupta202629528`, Section 2.2). LeWorldModel trains with it at a weight of 0.1 (`maes202619312`).

**Missing**

We found no JEPA evaluation on BPI Challenge 2012 or 2017, or on the standard next-activity and outcome tasks. The gap-filling pass searched arXiv titles and abstracts and OpenReview. SE-JEPA could change this, because its abstract does not name its four datasets (`sejepaevents2026`, abstract only). The wider claim of no JEPA on process logs is false. SupplyChain-JEPA pretrains on BPI Challenge 2019 among ten sources and is tested on the Cargo 2000 log, with mixed results (`zhang2026supplychainjepa`, Tables 2 and 3).

**What this means for our study.** We can claim a controlled test, not a new method. The controls should include masked modelling with the same encoder, an untrained predictor, a shuffled target and a copy of the current state. We should compare goal distance with a learned cost, because a loan case has several valid end states. At least five seeds are needed. One seed in three degenerated in `rodrigogines2026agenticjepa` (Table 5).

### 2.5 Multi-agent world models and world models for LLM agents

**Settled**

Predicting the result of each candidate and then choosing is an established pattern. It exists in text (`gu2024webdreamer`, `chae2024wma`), for repairs (`zhao2026agentblackbox`) and for edits to an agent system (`yu2026harnessworld`). ProgRouter does it for LLM choice with a scalar progress target (`li2026progrouter`, Eqs 3 and 15).

Prediction trained only on the observed next state ranks candidates weakly. Losses that separate candidates help in two papers (`shlomi2026embedplan`, Table 7; `li2026discriminative`, Table 1).

**Contested**

*Whether better prediction gives better decisions.*

- A collective-state JEPA for robots lowers value error by 45.46% without lowering plan regret (`gazzaev2026csjepa`, Section VII; simulation only).
- Better one-step latent ranking did not help theorem search, 282.3 of 987 solved against 308 (`choudhary2026leanjepa`, Table 2; read in part).
- LLM agents gain little from a simulator used as a tool (`qian2026foresight`, Table 2).
- RSI-Anything beats a capacity-matched verifier by 2.83 points, with an interval of 0.17 to 5.50 (`cui2026rsianything`, Section 3.1).

*Whether a multi-agent JEPA helps.* MA-JEPA matches or exceeds the best model-based mean on four of eight game maps (`kaplowitz2026majepa`, Table 1). A conference listing by the same authors claims seven of nine.

*Whether skill transfers.* EmbedPlan falls to 6.6% across domains, where chance is 3.9% (`shlomi2026embedplan`, Table 5).

**Missing**

- We found no paper that trains a world model on LLM-agent workflows and uses it to route between agents. GAIT comes nearest for supervision. It trains a JEPA on tool-agent traffic and blocks actions, on simulated agents (`comi202614080`, Table 1).

**What this means for our study.** We need the gap between random, static and oracle routing before training anything. We should add a loss that separates candidate agents, and collect branched runs from the same state. We should evaluate live. In one study of model switching, replay stayed valid in only 3.2% and 8.0% of cases after an early swap (`gonuguntla2026replay`, Table 1).

### 2.6 Predictive process monitoring and event sequences

**Settled**

The outcome benchmark is defined. The best XGBoost AUCs for accepted, declined and cancelled are .70, .62 and .70 on BPI 2012. For accepted, refused and cancelled they are .84, .81 and .80 on BPI 2017 (`teinemaa2019outcome`, Table 8). Each is the best of 11 configurations chosen after the fact. The label rule, the last offer event, comes from the authors' code.

Evaluation faults inflate results. The strict temporal split keeps only training cases that finish before the test period (`weytjens2021leakage`, Section 5.5). That paper debiases the end of the dataset and the start of the test set. It does not debias the ends of the training set, which it leaves to the researcher. ProcessTransformer's remaining-time error on BPI 2012 rose from 4.6 to 7.8 days when re-run (`stritzel2025spice`, Table 4). The split differed from the original.

Language models add little for next activity. A small recurrent model is best on both logs (`oyamada2025llm`, Table 2). Language pretraining gives no consistent benefit in `weytjens2026goliath` (Section 4.1).

**Contested**

*Classical against deep models for outcome.* XGBoost is best in 15 of 24 tasks, but its lead over random forest and logistic regression is not significant (`teinemaa2019outcome`, Table 8, Figure 5). Classical models also lead in `stevens2022guidelines` (Table 2), which omits both BPI logs. A third paper reports that deep learning generally wins (`kratsch2020comparison`, abstract only).

*Self-supervision on BPI logs.* SiamSA-PPM uses a BYOL objective. It scores 79.48 against 83.47 on BPI 2012 next activity and 85.65 against 88.77 on BPI 2017 (`vanstraten2025siamsa`, Table 2). It also loses on all three BPI 2012 outcomes (Table 3). Its outcome labels differ from those of `teinemaa2019outcome`, so the numbers are not comparable. Our reading of its released code found a frozen encoder, contrary to the paper, and prefixes that include the label event. We did not run that code.

*Transfer between logs.* ProcessGFM reports next-activity transfer from BPI 2012 to 2017 at 78.9% (`hu2025processgfm`, Table 9). We treat this as weak, because its in-domain model saw test cases in pretraining and its split is unclear. Outcome transfer exists between IT service logs, at AUC .711 without target training (`weinzierl2025transfer`, Table 9).

**Missing**

- We found no outcome transfer from BPI 2012 to BPI 2017. This is unconfirmed. Three relevant works could not be read (Section 5).
- We found no frozen linear probe used as a stated protocol on BPI logs.
- We found no study with one encoder that compares latent, masked and next-event prediction on event logs.

These three rest on four arXiv queries, 17 OpenAlex queries, 12 web searches, citation lists and the gap-filling pass.

**What this means for our study.** We should fix the encoder and change only the objective. XGBoost, logistic regression and a last-activity count are required baselines. We must decide ourselves how to trim the training set. Published AUCs do not use the strict split, so we must re-run the baselines. A good result on loan logs would show a useful representation. It would not show that the model can route agents.

### 2.7 Agent traces and failure analysis

**Settled**

Locating the decisive error is hard for LLM judges. All-at-once judging scores 12.50% against 19.06% for random on part of Who&When (`zhang2025whowhen`, Table 1).

Learning normal runs and flagging surprise is an established idea. MASC predicts the next step's embedding (`shen2025masc`, Eqs 7 to 12). FABLoc compares a predicted latent with a stop-gradient latent (`zhu2026fabloc`, Eq. 6), without using the name JEPA. Its training also uses failure labels.

Simple models are strong. An automaton equivalent to a bigram reaches 0.934 bits, against 2.439 for unigram and 0.729 for the best learned model (`cho2026automata`, Table 2).

Public labels leak. A one-step TF-IDF classifier finds 95 to 100% of faulty steps in two systems of Who&When Pro (`xu2026auditing`, Table 2).

**Contested**

*Whether prediction error detects failure.*

- MASC reports step AUROC of 77.84% and 75.62% (`shen2025masc`, Table 1). These are for the better of two backbones, without ground truth. Step accuracy is only about 21%.
- An independent test finds false alarms on 74.36% of successful runs (`zhu2026fabloc`, Table 1). The rate varies widely by domain.
- Organic failures score AUROC 0.31 to 0.42 in one study (`dubey2026realtime`, Section 1).
- On MAADBench, the best one-class detector reaches 0.70 against 0.88 for supervised XGBoost (`ma2026maadbench`, Figure 5). This is anomaly detection against step labels, not run success.

*Whether pooled AUROC means anything.* A task-difficulty oracle scores 0.945 pooled and 0.500 within task (`esfandyaridoulabi2026disentangling`, Table 2). The second value holds by construction. Trajectory predictors in the same table reach 0.52 to 0.65 within task. The corpora are single-agent.

*Whether comparisons agree.* AgentForesight reports a baseline at 46.56 (`zhang2026agentforesight`, Table 1). FABLoc reports 56.58 for the same baseline and dataset (`zhu2026fabloc`). The gap therefore depends on the set-up.

**Missing**

- We found no public dataset with real orchestrator choices, both outcomes, repeated runs per task and enough traces per system.
- We found no labels for misrouted runs.
- We found no comparison of a JEPA objective with reconstruction or supervised objectives on agent traces.

Four planned arXiv queries never ran in the first pass, so close work may be missing.

**What this means for our study.** Failure detection should be a within-task test on repeated runs, scored at fixed step indices. MAADBench-Full is the best public option we examined. It has 1,473 successful and 3,727 failed runs and an MIT licence (`ma2026maadbench`; our own count). Logged next-agent labels measure imitation, not routing quality. In AFTraj coding handoffs, always predicting the majority agent is right every time (`zhang2026agentforesight`; our own count).

### 2.8 Evaluation methodology

**Settled**

One run is not enough. Ten repeats of one agent span 2.2 to 6.0 points on SWE-Bench-Verified (`bjarnason2026randomness`, Table 1). On a single machine-learning task, three-run comparisons favour the weaker option 28 to 44% of the time (`delarubia2026identical`, Section 1). Temperature 0 does not guarantee identical output (`atil2024nondeterminism`, Section 7.1; hosted models).

Paired differences and clustered errors are the right tools (`miller2024errorbars`, Section 1). That paper's unit is the question. Using the task as the unit is our adaptation.

Tokens do not predict latency. One monitoring agent cut tokens by 29.68% and raised latency by 37.27% (`lin2025supervisoragent`, Tables 6 and 7).

**Contested**

*The share of routing in a run.* One study gives 19.4% of elapsed time, on one task (`controlflowtax2026`, Section 1). Another gives 16.9% to 25.2% of tokens and no time (`hao2026bigmas`, Figure 7). Neither uses local models.

*Whether coordination helps small models.* With a 3B local model, repeated sampling scored 86.8% on GSM8K against 81.0% for debate at higher token cost (`yagubyan2026sampling`, Table 2). The agents share one model and the tasks need no tools.

*Whether LLM reviewers favour LLM-written papers.* A simulation says yes (`li2025llmreval`, Table 2). A study of real reviews of LLM-assisted papers attributes the pattern to leniency towards weaker papers (`sharma2026llmfavor`, Table VIII).

**Missing**

- We found no wall-clock share of routing for local open-weight models.
- We found no pre-registered non-inferiority test of a learned router against an LLM supervisor. TabAgent's live test used no margin, and its interval runs from -18.8 to +16.7 points (`levy2026tabagent`, Table 3).

arXiv rate limits narrowed this search, and it did not cover operations-research venues.

**What this means for our study.** We should measure our own routing share first. If 19.4% carried over, removing routing could cut time by at most about a fifth, unless the trajectory also changed. For one binary outcome per task and arm, a paired non-inferiority test exists (`tango1998equivalence`, abstract only). By our own calculation, a 5-point margin with three repeats needs about 550 tasks. It uses illustrative variances from `miller2024errorbars` (Eq. 9), so pilot values must replace them. WorkBench has 69 templates (`styles2024workbench`, Table 3), so its effective sample is well below its 690 tasks.

## 3. Cross-cutting findings

1. **Simple baselines are strong in every area.** Examples are kNN for LLM routing (`lu2026routingplateau`, Table 1), boosted trees on outcome logs (`teinemaa2019outcome`, Table 8), bigrams on agent traces (`cho2026automata`, Table 2) and per-task frequencies on familiar tasks in GAIT (`comi202614080`, Table 1).
2. **Offline routing accuracy does not predict task success.** Doubling route fidelity left quality flat over 23,375 task rows (`decisionbench2026`, Section 6.1). Offline and live rankings differ in `yang2026twinrouterbench`. In simulation, a static policy had the lowest selection accuracy yet better quality than random (`agrawal2025metaorch`, Table 3).
3. **Pooled failure detection largely measures task difficulty.** The evidence is one study of single-agent corpora (`esfandyaridoulabi2026disentangling`, Table 2) and our own count on MAADBench (`ma2026maadbench`). There, puzzle count predicts failure at 0.75 pooled and 0.50 within task. One paper claims its signal survives difficulty controls (`sherawat2026probing`, abstract only).
4. **Logs with one action per state do not identify the effect of another action.** The proof assumes a local linear model and no variation of the action within a state (`wu202628350`, Proposition 1; results not read in full). Applying it to discrete agent choice is our inference.
5. **JEPA gains often vanish under matched controls.** See `gupta202629528` (Table 1), `wang2026guijepa` (Table 8), `reddy202616795` (Tables 1 and 2) and `sengupta202615394` (Section I). There are exceptions. A collective-state JEPA for robots cuts state error by 28.4% against a matched reconstruction control (`gazzaev2026csjepa`, Section VI-A).
6. **Better prediction does not ensure better decisions.** See `gazzaev2026csjepa` (Section VII) and `choudhary2026leanjepa` (Table 2).
7. **Agent choice may offer little headroom when all agents share one model.** Role choice mattered less than LLM choice in `rajib2026gated` (Table 2). MasRouter shows the same direction with smaller gaps (`yue2025masrouter`, Table 3). The step to our testbed is our inference.
8. **Sampling units change conclusions.** One routing gain was certified with prompts as the unit and withheld with workload cells (`sun2026routeguard`, RouterBench results).

## 4. Competitor table

All laptop judgements are untested. They refer to 24 GB Apple silicon with local models. "Not judged" means no reviewer recorded a view. "None found" for code means no link in the paper text.

| Competitor | What it routes | Code and licence | Training code and data | One laptop, local models |
|---|---|---|---|---|
| MasRouter `yue2025masrouter` | LLM, role, mode | github.com/yanweiyue/masrouter, Apache-2.0 | Scripts and loaders; no weights seen | Router yes; needs a local pool |
| Symphony-Coord `guan2026symphony` | Agent | None found | No | Simple enough to reimplement |
| SkillOrchestra `wang2026skillorchestra` | Mode, then agent (LLM-tool pair) | github.com/jiayuww/SkillOrchestra, Apache-2.0 | Learning code; FRAMES splits | Orchestrator yes; published pools no |
| SLM routers `kondapalli2026slm` | Agent, per query | None found | No; private logs | Size yes; not reproducible |
| WorkflowOps `cheng2026workflowops` | Agent, planned before the run | None found | Nothing trained | Matcher yes; results no |
| ProgRouter `li2026progrouter` | LLM | None found | No | Partly; 80B coordinator will not fit |
| MeterRouter `xu2026meterrouter` | Role, LLM, edges | None found | No | Policy yes; pool no |
| AgentBalance `cai2025agentbalance` | LLM and topology | github.com/usail-hkust/AgentBalance_, no licence | Training script, loaders | Router yes; full pool no |
| EvoRoute `zhang2026evoroute` | LLM | github.com/bingreeky/evo-route returned 404 | No | Not with the published pool |
| AOrchestra `ruan2026aorchestra` | Creates agents with tools and LLM | github.com/FoundationAgents/AOrchestra, Apache-2.0 | No training code or trajectories seen | Unlikely |
| Conductor `nielsen2025conductor` | Workflow and LLM | None found | No | 7B policy yes; workers no |
| STRMAC `wang2025strmac` | Agent, each step | None found | No | Not judged |
| AnyMAC `wang2025anymac` | Agent and context, each step | github.com/SongW-SW/AnyMAC, no licence file | Scripts and small datasets | Not judged; 117M router, GPT-4 agents |
| Puppeteer `dang2025puppeteer` | Agent, each step | github.com/OpenBMB/ChatDev/tree/puppeteer, no licence on branch | Code, data, example logs | No; 70B policy |
| Gated-Memory Routing `rajib2026gated` | Role and LLM, each step | github.com/rajibrhasan/gated-memory-routing, Apache-2.0, no code in it | No | Not judged |
| Trinity `xu2025trinity` | LLM and role, each turn | None found | No | Not judged; pool includes paid models |
| Critique-and-route `critiqueroute2026` | Agent (different LLMs) | None found | No | Not judged |
| REDEREF `rederef2026` | Agent | None found | Nothing trained in advance | Not judged |
| IC-Q `li2026handoff` | Next agent at handoff | None found | No | Not judged; GPT-4o-mini agents |
| TabAgent `levy2026tabagent` | Tool live; sub-agent offline | github.com/dolev31/TabAgent, Apache-2.0 | Library, scripts, folds | Not judged |
| Control-Flow Tax `controlflowtax2026` | Next workflow step | github.com/Czk0712/Workflow_routing returned 404 | No; proprietary decision model | Not judged; hosted models |
| LAMaS `lamas2026latency` | Topology, operators | github.com/loopleap-lab/LAMaS, Apache-2.0 | Training code, some data, weights | Not judged; gpt-4o-mini agents |
| LatentGate `ratnakar2026latentgate` | Agent, per query | github.com/shivoxaham/latentgate, Apache-2.0 | Data and notebooks | Not judged; frozen 1.5B model |
| MATA `cai2026mata` | Next agent state | github.com/ControlNet/MATA, Apache-2.0 | Listed as unfinished in README | Not judged |
| PDDL orchestrator `halo202621740` | Next repair agent | None recorded | No release found | Not judged; 8B router |
| DeOrch `deorch202607556` | Plan, then agent match | anonymous.4open.science/r/DeOrch-code-F8D3, not checked | Not checked | Not judged |
| GRADE `grade202610836` | Agents, per query | github.com/parmanu-lcs2/grade, licence not checked | Not inspected | Not judged |
| ReLay `relay2026` | Next agent, latent signals | Unknown (abstract only) | Unknown | Unknown |
| Switchyard `switchyard` | LLM | github.com/NVIDIA-NeMo/Switchyard, Apache-2.0 | Library | Yes, as a proxy |
| semantic-router `semanticrouter` | Tool or closed set | github.com/aurelio-labs/semantic-router, MIT | Library | Yes |

SupervisorAgent was on our seed list, but it monitors and does not route (`lin2025supervisoragent`).

## 5. Open items

| Item | Status | Why it matters |
|---|---|---|
| ReLay (`relay2026`) | OpenReview PDF refused; abstract only | It selects the next agent with latent signals. It is the largest risk to our main gap claim. |
| SE-JEPA (`sejepaevents2026`) | Abstract only; four datasets unnamed | One could be a BPI log, which would break our claim about BPI 2012 and 2017. |
| Beloshitskiy, Hasselt master thesis, 2022, handle 1942/38433 | Closed access; no matrix record, so no key | Its title covers transfer for process outcome prediction. Its logs are unknown. |
| `chatziminas2026transfer`, `chen2022bert` | Full texts not opened | Both concern transfer in process monitoring. Their logs are unknown. |
| Enterprise-JEPA (`enterprisejepa2026`) | Abstract and repository documents only | It ranks tool plans by predicted latent, the closest mechanism in enterprise workflows. |
| `kratsch2020comparison` | Abstract only | It is the main evidence that deep models beat classical ones for outcome. |
| LR-JEPA (`laitenberger202635332`) | Acceptance not confirmed on OpenReview | We should not state the venue as fact until checked. |
| Control-Flow Tax (`controlflowtax2026`) | Repository returned 404 | It holds the only elapsed-time share we found. |
| Papers citing MAST (`cemri2025mast`) | 200 of 1,734 retrieved | Unscreened citations could include routing or failure work. |
| JEPA position paper (`lecun2022path`) | Not opened | We should not cite its content until read. |

The closest JEPA papers appeared within the last year. We should repeat the search before submission.
