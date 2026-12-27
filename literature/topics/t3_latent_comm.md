# t3_latent_comm: latent and non-text agent communication

Reviewed 2026-12-27. 70 papers recorded in `t3_latent_comm.csv`: 22 from the full text, 48 by abstract, of which 2 excluded. Bracketed names are CSV keys.

## Search strings and sources actually used

**arXiv API** (`abs:` field; hits in brackets)

1. "latent communication" AND agents AND "language model" (19)
2. ("hidden states" OR "hidden-state") AND "multi-agent" AND (router OR routing OR orchestrator) AND LLM (2)
3. ("world model" OR JEPA OR "next-state") AND LLM AND (routing OR orchestration) AND "multi-agent" (6)
4. "KV cache" AND "multi-agent" AND communication (29)
5. "latent collaboration" OR ("beyond tokens" AND agents) (17)
6. ("continuous thought" OR "latent thoughts" OR activations) AND "multi-agent" AND LLM (258, first 60 seen)
7. ("hidden states" OR "hidden state" OR "latent state") AND ("agent selection" OR "agent routing" OR "next agent" OR "select agents" OR orchestrator) (13)
8. ("joint-embedding predictive" OR "joint embedding predictive" OR JEPA) AND (LLM OR "language model(s)") AND agent (11)
9. "world model" AND "multi-agent" AND (orchestrator OR orchestration OR "agent selection" OR router) (9)
10. "latent routing" OR "latent router" OR "latent orchestration" OR "latent-space routing" OR "routing in latent space" (17)
11. (decentralized OR "self-organizing" OR "without a central") AND "multi-agent" AND LLM AND (routing OR orchestrator) (35)

**General web search**, about 16 queries on: hidden states deciding the next agent; KV-cache and activation communication; LatentMAS follow-ups and critiques; JEPA or latent world model for agent routing; next-state embedding orchestrators; supervisor-free systems; Trinity code release.

**Other sources:** Semantic Scholar (citations and references), arXiv HTML full text, arXiv abstract pages, ACL Anthology, GitHub pages and commit feeds.

## Seeds snowballed

Both seeds were snowballed through the Semantic Scholar Graph API.

| Seed | Forward (citing) | Backward (references) |
|---|---|---|
| LatentMAS | 113 | 77 |
| Beyond tokens | 17 | 36 |

Titles and abstracts were filtered by pattern for routing, orchestration, world models, JEPA and supervisors, then read by hand. No other paper was snowballed.

## Seed verification

| Identifier | Title in the brief | Title found (arXiv API) | Status |
|---|---|---|---|
| arXiv:2511.20639 | Latent Collaboration in Multi-Agent Systems | Latent Collaboration in Multi-Agent Systems (first author Jiaru Zou) | OK |
| arXiv:2606.05711 | Beyond Tokens: A Unified Framework for Latent Communication in LLM-based Multi-Agent Systems | Beyond tokens: a unified framework for latent communication in LLM-based multi-agent systems (Yingzhuo Liu) | OK, capitalisation differs |

## Synthesis

**Settled**

- *Communication and routing are different problems.* Latent-communication papers change what one agent passes to the next. LatentMAS keeps a fixed order [zou2025latentmas]. The survey says a controller decides who speaks and that the channel is its only subject [liu2026beyondtokens, Section 3.1].
- *A small model can choose the next agent from a latent state, without an LLM writing out the choice.* Trinity does so every turn from a 0.6B model's hidden state [xu2025trinity]. STRMAC does so every step by matching a state vector to agent vectors [wang2025strmac]. Gated-Memory Routing uses a learned execution memory [rajib2026gatedmemory].
- *Passing hidden states needs access to model internals.* Activation passing "will not work with black-box API access" [ramesh2025activations, Section 5].
- *Skipping text generation saves time against text-based multi-agent systems* [zou2025latentmas; tao2026latentcommbench].

**Contested**

- *Whether latent channels carry useful content.* Several independent studies say mostly not, for training-free methods. Prompts alone beat LatentMAS [yang2026latentlens, Table 3]. Removing its cache changes accuracy by 0.00 [zeng2026lossless, Table 3]. Swapping in another example's cache makes little difference unless the sender holds private information [cheng2026causalaudit, Table 2]. A second audit finds mixed effects that change sign with model size [zhang2026latentaudit].
- *Whether multi-agent runs beat one agent.* With equal compute, a single agent matches or passes text-based systems on two of three tasks [zeng2026lossless, Table 2]. With one shared base model, a single conversation gives similar accuracy on most tasks at equal or lower cost [xu2026oneflow, Tables 1 and 2].
- *Whether learned routing is worth it over simple choices.* STRMAC clearly beats a random chain, yet on one setting a fixed single agent beats STRMAC (56.1 vs 55.3) [wang2025strmac, Table 5]. In Gated-Memory Routing, random roles cost only 2 to 4 points, while random model choice costs far more [rajib2026gatedmemory, Table 2]. RouterDC falls below random in two separate papers [xu2025trinity, Section 4.2; cheng2026latentrouter, Table 1].
- *Whether predicting the next state helps selection.* GUI-JEPA scores candidate actions in JEPA latent space, and a randomly initialised predictor does as well as one pretrained on screen dynamics [wang2026guijepa, Table 8]. Two further papers argue that plain next-state prediction is misaligned with choosing among candidates [li2026dwm; liu2026djepa].

**Missing**

- No paper found routes between LLM agents from a predicted next-state embedding.
- No paper found measures the supervisor's share of time or tokens in a running workflow. The nearest are an organiser's output of 200 to 400 tokens per query [jin2026primitives, Appendix F] and the latency of one LLM routing call, about 2 seconds [ratnakar2026latentgate, Table 2].
- Mismatched-state controls are now used for communication. A keyword check of seven routing papers read in full found no test that swaps in another example's state to show that the router uses it.

**What this means for the project**

1. The defensible question is narrow: does a next-state prediction objective beat the same encoder trained directly to choose? Routing from an embedding is not new.
2. The most relevant evidence on that question is negative [wang2026guijepa], though it comes from one agent's GUI actions and not from routing between agents.
3. Required baselines: random, best fixed agent, a linear probe on frozen embeddings, a direct classifier on the same encoder, a randomly initialised predictor, and one agent playing all roles.
4. Required control: replace the state embedding with one from another task. If routing quality holds, the state is not being used.
5. Whitening frozen embeddings deserves a test. It was worth 17.2 points in LatentGate, but it hurt a sentence-embedding model on another dataset [ratnakar2026latentgate, Table 4 and Section 6.2].

## Answers to the topic questions

### 1. How does latent communication differ from latent routing? Does any paper use latent states to decide who acts next?

Latent communication replaces the message between agents whose order is already set. Latent routing uses a state representation to set that order. Either can be used without the other.

Yes, several papers use latent states to decide who acts:

| Paper | When it decides | What it decides from | Location |
|---|---|---|---|
| xu2025trinity | Every turn | Hidden state of a separate 0.6B model | Section 3, Table 2 |
| wang2025strmac | Every step | State vector matched to agent vectors | Eq. 3.1 to 3.3 |
| rajib2026gatedmemory | Every step | Gated memory vector | Table 1 |
| ghasemabadi2026mhlc | During a run | Acting model's own hidden states (stay or hand off) | Section 3, Table 1 |
| ratnakar2026latentgate | Once per query | Frozen model's hidden states | Table 2 |
| jiang2026ceramoa | Once per query | Distance between a predictor and a frozen random target | Eq. 2 to 4 |
| cheng2026latentrouter | Once per query, between models | Predicted quality of each candidate | Table 1 |

None of them predicts the next state.

### 2. What speed and token savings are reported, against which baselines?

| Paper | Saving | Baseline | Location |
|---|---|---|---|
| zou2025latentmas | Tokens down 70.8% and 83.7%; about 4x faster | Text multi-agent | Section 4.1 |
| zou2025latentmas | Slower: 512 s vs 369 s (ARC-E, Qwen3-4B) | Single agent | Table 1 |
| tao2026latentcommbench | LatentMAS 2.14 vs 4.82 GPU-s, but accuracy 33.33 vs 67.85 | Four-agent text | Table 2 |
| fu2025c2c | 3.46x, 1.51x and 14.41x faster | Text-to-text | Table 4 |
| ye2025kvcomm | Up to 7.82x faster first token (prefill only) | Recomputing the context | Table 2 |
| wang2025strmac | 897.1 vs 4158.6 tokens | Central instructor agent | Table 1 |
| ratnakar2026latentgate | 28 vs 2075 ms per routing decision | GPT-4.1 router | Table 2 |
| wang2026guijepa | 51.5 to 74.3 vs 206.7 ms per action | 7B model on vLLM | Table 3 |

The large communication savings are against text multi-agent systems. Against a single agent they shrink or reverse. Only the STRMAC and LatentGate rows concern the routing decision. The STRMAC figure covers the whole run, not the routing step alone.

### 3. Which methods need white-box access, and which work with black-box agents?

- **White-box on sender and receiver:** all the hidden-state, activation and KV-cache methods. Most also need the same model on both sides. Methods for different models include C2C, DenseComm, Draft-KV, Vision Wormhole, CacheFuse and HeteroFold.
- **White-box on one model:** Multi-Head Latent Control needs the first model's hidden states; the fallback can be an API [ghasemabadi2026mhlc].
- **White-box because agents are trained:** CERA-MoA [jiang2026ceramoa].
- **Black-box agents work:** Trinity, Gated-Memory Routing, Puppeteer, LatentGate and LatentRouter, because the router reads text or outcomes. STRMAC's router also reads text, but it builds agent vectors from the agent model's own embedding layer.

Our design belongs in the black-box group if it embeds text traces with its own encoder.

### 4. Does anything reduce the need for a supervisor, and so change the ceiling on savings?

Yes, but not latent communication by itself. Agent Primitives still uses an LLM organiser [jin2026primitives].

- **One agent plays all roles:** similar accuracy on most tasks at equal or lower cost when all agents share a model [xu2026oneflow, Tables 1 and 2].
- **The model organises itself:** Octopus decides when to fork and read other branches, reaching 48.3% vs 44.9% for a single trained agent, at over three times the inference cost [sha2026octopus, Tables 2 and 10].
- **Agents choose the next agent locally:** BiRouter, DEALS and IC-Q, read by abstract only [yang2025birouter; huang2026deals; li2026handoff].

Our inference, not a published result: if messages get cheaper while the supervisor stays textual, the supervisor's share of the total rises, although the total falls. The ceiling has to be measured on our own testbed before training anything. Decision Span offers a hardware-independent way to do that [paul2026decisionspan].

## Threats to our novelty

1. **GUI-JEPA** [wang2026guijepa]: encodes the state, produces one JEPA latent per candidate action and picks by score, with code under MIT. This is our mechanism applied to GUI actions. What remains different is the setting (choosing agents) and the input (workflow traces).
2. **Discriminative and decision-aligned world models** [li2026dwm; liu2026djepa]: already make the case for training predictions to separate candidates.
3. **LatentRouter** [cheng2026latentrouter]: already predicts the result of choosing each candidate and routes on it, for models and with a scalar target.
4. **STRMAC, Trinity and Gated-Memory Routing** [wang2025strmac; xu2025trinity; rajib2026gatedmemory]: already replace the LLM supervisor's choice with a small learned model over a latent state.
5. **CERA-MoA** [jiang2026ceramoa]: already uses a latent prediction error as the routing score.

The combination of a next-state objective, workflow traces and agent selection was not found. That is a statement about this search, not proof that it does not exist.

## Limits of search

- One reviewer and no second screener. "Full" means the full text was opened and the fields were taken from it; long papers were read by section, not line by line. `xu2026oneflow` and `sha2026octopus` were read most selectively.
- Search 6 returned 258 hits and only the first 60 were seen. For searches 1 to 11, most hits were judged on title alone and are not recorded as rows.
- Semantic Scholar lists were filtered by pattern, so a paper with unusual wording could be missed.
- OpenReview, DBLP and Google Scholar were not searched. Conference venues come from the authors' arXiv comments, except LatentGate (ACL Anthology).
- `year` is the year of first posting on arXiv, so it can precede the venue year.
- Metadata for `li2026dwm`, `liu2026djepa` and `zhang2026relay` (marked `publisher_page`) came from the arXiv abstract page, not the API.
- No code was run. Repositories were checked for contents, licence and last commit only. No code link was found for Trinity, STRMAC, CERA-MoA, LatentLens, Agent Primitives or Decision Span. The Gated-Memory Routing repository holds only a licence file.
- LatentRouter's router latency appears only in a figure and was not extracted.
- Trinity reports two different averages for its LLM coordinator (53.76 in Table 8, 64.14 in the text of A.7.3). This was not resolved.
- Abstract-level rows carry no numbers.
