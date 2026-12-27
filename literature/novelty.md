# Novelty statement

Date: 2026-12-27. Basis: 514 unique records in `literature/matrix.csv` (204 read in full), nine topic write-ups in `literature/topics/`, identifier checks in `literature/verification_report.csv`, and an independent spot-check in `literature/spotcheck_report.md`. Keys in backticks refer to `matrix.csv`. Corrections in `literature/corrections.csv` override the topic write-ups.

All statements of absence below mean "we found none in the searches logged in the topic files". The field moved quickly in the last quarter of 2026, and the search must be repeated before submission.

## 1. Verdict

The gap exists but it is narrow, and the evidence that surrounds it leans against the idea.

**Already published, so not claimable:**

| Claim we might have made | Why it is taken |
|---|---|
| A small non-LLM model can make routing decisions fast | Reported decision times of milliseconds to about 0.1 s in several systems (`levy2026tabagent`, `guan2026symphony`, `kondapalli2026slm`) |
| Choosing the next agent from a learned embedding of the workflow state | `wang2025strmac`, `wang2025anymac`, `rajib2026gated` |
| Predicting a consequence for each candidate, then routing on it | `li2026progrouter` predicts a scalar progress gain per candidate LLM |
| Replacing the LLM's next-step decision with a small model, and measuring the share of time that decision takes | `controlflowtax2026` (one workflow; proprietary decision model) |
| Predicting the next-state embedding for each candidate action and choosing from it | `rodrigogines2026agenticjepa` (text workflows, one agent), `wang2026guijepa` (GUI actions), `laitenberger202635332` (language actions), `adarsh2026erpjepa` (enterprise software) |
| A fast latent scorer with fallback to an LLM | `wang2026guijepa` (score-margin fallback) |
| JEPA on discrete event sequences | `math2026desjepa`, `gupta2026jepaehr` |
| A JEPA-type objective on business process data | `zhang2026supplychainjepa` pretrains on sources that include BPI Challenge 2019 |
| A latent-prediction objective on BPI 2012 and 2017 | `vanstraten2025siamsa` (BYOL-style, not future prediction) |
| Next-state embedding prediction on multi-agent traces to flag failures | `shen2025masc`, `zhu2026fabloc` |

**Not found, so claimable with the wording given:**

1. No work that chooses which LLM agent acts next from a predicted next-state embedding. Related work applies latent prediction to the tool or screen actions of a single agent.
2. No comparison of a latent-prediction objective with masked modelling, supervised training, gradient-boosted trees and floor baselines on the same agent-routing data and labels.
3. No JEPA evaluation on BPI Challenge 2012 or 2017, on the standard outcome tasks, under a strict temporal split with a frozen-encoder probe.
4. No outcome-prediction transfer from BPI Challenge 2012 to BPI Challenge 2017.
5. No public dataset at scale with correct next-agent labels and executed task success. Such labels have been built (`cai2026mata`) but we found no release.

Claims 1 and 4 each depend on a paper we could not open (section 5).

## 2. The precise gap

> Whether a JEPA objective adds anything to the routing step of an LLM multi-agent system, when it is compared on identical inputs and labels with simpler learned routers and with the controls that have undone JEPA results elsewhere (a predictor left at random initialisation, shuffled targets, copying the current state), and when the available gain is first bounded by measuring the routing step's share of time and the difference between random and oracle routing.

The contribution is the controlled test and the measurements around it. The mechanism is not new.

## 3. The three closest papers

### 3.1 ProgRouter (`li2026progrouter`, arXiv:2608.25992)

*What it does.* In a multi-agent workflow it predicts, for each candidate at each step, a scalar gain in a hand-designed progress score, and routes on that prediction (its Equations 3 and 15). It runs local models through Ollama.

*How we differ.*
- It chooses which LLM serves a step. We choose which specialist agent acts.
- Its target is a scalar from a hand-designed progress function. Ours is the embedding of the next state from a target encoder, with a separate head that turns a predicted embedding into a score.
- It has no random or round-robin router and no objective ablation. In its own Table 1, always using one large model scores 97.1% against 93.0% for the router. We include every floor and the matched objective controls.
- We found no code link.

*What a sceptic will say.* "Yours is ProgRouter with a vector target." Our answer has to be empirical: the `supervised_transformer` and `gbt` routers in our design predict the routing label directly, and the JEPA router must beat them.

### 3.2 Agentic-JEPA (`rodrigogines2026agenticjepa`, doi:10.5281/zenodo.20237490)

*What it does.* It predicts the next-state embedding for every valid action in text environments that imitate workflows, and takes the action whose predicted state is closest to a goal embedding. It is a single-author preprint without peer review.

*How we differ.*
- Its candidates are the actions of one agent. Ours are agents in a running multi-agent system with real tool use.
- It uses goal distance. We do not: a workflow has several valid end states, and goal distance can mis-order actions even with a perfect predictor (`laitenberger202635332`, Proposition 1). We use a learned value or classification head over predicted embeddings.
- It reports 100% success on training environments and 0% on unseen ones for one seed (three-seed means 70% and 4.8%; `corrections.csv`), and random choice beats it over all environments. We split by task template, so every test task is unseen in that sense, and we report every seed.

*What a sceptic will say.* "The same idea already failed to generalise." That is a fair prior, and the reason the pre-registration treats a null result as a likely outcome.

### 3.3 The Control-Flow Tax (`controlflowtax2026`, arXiv:2611.32365)

*What it does.* It measures how much of an agent workflow's cost, tokens and time go to control decisions (42.5% of cost, 66.5% of input tokens and 19.4% of elapsed time, on one task), and replaces the LLM's next-step choice with a specialised decision model.

*How we differ.*
- Its decision model is proprietary and its size is not disclosed. Ours is small, open and trained from scratch, with code released.
- It reports no random, round-robin or static router and no non-inferiority test with a stated margin.
- It uses hosted models. We use local open-weight models on one laptop, where the routing share may differ, and we measure it ourselves.
- It does not ask which training objective the decision model needs. That is our question.

*What a sceptic will say.* "H1 is already shown." Largely yes. A positive H1 here would confirm it in a different setting with stricter controls. H2 is where the new information is.

## 4. The next ring

| Paper | Relation | Difference |
|---|---|---|
| GUI-JEPA (`wang2026guijepa`) | Per-candidate JEPA latents replace a generative decision, with score-margin fallback | Screen actions of one agent. Its own ablation shows that pretraining the predictor adds nothing, although removing the predictor costs 14 to 20 points. We adopt both controls |
| STRMAC (`wang2025strmac`) | A small encoder embeds the state and matches it to agents at each step | Embeds the current state only; no prediction of the next state; no objective comparison |
| TabAgent (`levy2026tabagent`) | Boosted trees on trace features replace LLM decision components | Its live test replaced a tool shortlister, not routing; routing was scored offline. It supplies the baseline most likely to beat us |
| MASC (`shen2025masc`), FABLoc (`zhu2026fabloc`) | Next-step embedding prediction on multi-agent traces to flag failures | Monitoring, not routing. They make H5 a replication. Independent tests found them at or below random in several settings (`zhang2026agentsov`) |
| SiamSA-PPM (`vanstraten2025siamsa`) | BYOL-style pretraining on BPI 2012 and 2017 | No future prediction; accuracy only; loses to supervised baselines; released code leaves label events in the input |
| JEPA on clinical events (`gupta2026jepaehr`) | Same encoder, JEPA against masked modelling, frozen linear probes | Hospital records. Masked modelling wins all four tasks. Our H3 design copies its control structure on business logs |
| SupplyChain-JEPA (`zhang2026supplychainjepa`) | JEPA-type pretraining that includes BPI Challenge 2019 | Evaluated on shipment risk, not the standard outcome tasks; mixed results |

## 5. Items that could change this statement and need a human

1. **ReLay** (`relay2026`, an ICLR 2027 submission titled "Are We Ready for Latent Routing for Multi-Agent Systems?"). Only the abstract could be read; the PDF was refused to automated clients. Its abstract mentions latent signals for choosing the next agent and describes no predicted next-state embedding. If the full text does that, claim 1 falls.
2. **A 2022 Hasselt University master thesis** on transferring representations for process outcome prediction (seen in search results only; the library is closed to outside users). It may contain 2012-to-2017 transfer and would affect claim 4.
3. **SE-JEPA** (`sejepaevents2026`): its abstract does not name its four event benchmarks. If one is a BPI log, claim 3 needs rewording.
4. **Two transfer papers** (`chatziminas2026transfer`, `chen2022bert`) could not be read in full.

## 6. Recommendation: proceed, narrowed

Proceed, with the contribution stated as follows.

1. **A matched-control test of the JEPA objective for agent routing** (H2), with the comparators and controls of `PREREGISTRATION.md` section 5.2. This is the main contribution whichever way it comes out.
2. **A pre-registered measurement of what routing can save** on an open benchmark with local open-weight models: the routing share of time and tokens, and the gap between random, static, LLM and oracle routing (ceiling and headroom checks, H1).
3. **The first JEPA results we know of on BPI Challenge 2012 and 2017** under a strict temporal split with a frozen probe, few labels and cross-log transfer (H3, H4), against masked, next-event, BYOL-style and classical baselines re-run by us.
4. **A within-task replication of prediction-error failure detection** on agent traces, with trivial baselines (H5).

Do not claim: first learned agent router, first embedding-based router, first router without an LLM, first JEPA on event sequences or on business process data, or first latent prediction on agent traces.

The honest prior, from the closest controlled studies, is that the JEPA objective will match simpler objectives or lose to them. The project is still worth doing for three reasons. No such test exists for agent routing. The development phase gives the method a fair chance with the fixes the literature suggests (exploratory traces so that the effect of each agent is identified; a learned decision head in place of goal distance; a margin-based fallback). And a careful negative result with every floor baseline would itself be new for this setting.
