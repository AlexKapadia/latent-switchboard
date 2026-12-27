# t10 Economics of AI coordination

Date: 2026-12-27. The CSV holds 37 rows: 36 documents screened, 9 of them read in full, and one title that was not found. For `full` rows the main text was read; appendices were not always read.

Short titles used below:

- **Essay**: `imas2026economics`, "The Economics of Intelligence".
- **Companion**: `imas2026organizing`, "Organizing Intelligence". Page numbers are the printed ones; the PDF page is one higher.

## 1. Search strings and sources

Web search:

- "The Economics of Intelligence" Imas Koh Legg Google DeepMind competence coordination
- "Organizing Intelligence" Imas Koh Legg working paper pdf
- "Automating Intelligence" Alex Imas paper, and a variant with DeepMind, NBER, SSRN and Substack
- coordination cost multi-agent LLM economics theory "coordination" bottleneck not capability AI agents arXiv 2026
- criticism or response to either title, with "supercooperative" and critique

arXiv API:

- the seed titles with the first author
- abstracts containing "supercooperative"; abstracts containing "organizing intelligence"
- "coordination cost(s)" with "AI agents" in economics categories (no results)
- "coordination", "multi-agent", "single-agent", "equal" and "LLM" together
- titles containing "Coordination Tax", "Collaboration Gap", "Self-Organizing Agent Teams" or "Scaling Discovery through Test-Time Communication"

Also used: OpenAlex, Crossref, Semantic Scholar, the DeepMind Institute essay listing and the first author's site.

## 2. Snowballing

- **Backward** from the companion's reference list: Kim, Ord, Bertalanič, Yang, Cemri, Shapira, Dafoe, Gans, Ide, Hadfield, Garicano, Malone and Crowston.
- **Forward** from `hadfield2025economy` through Semantic Scholar: led to `tomasev2026delegation` and `tomasev2025distributional`.
- **Forward** from the companion: Semantic Scholar refused the request (rate limit) both times. An arXiv abstract search found one follow-up, `aparicio2026markets`.

## 3. Seed verification

| Seed | Identifier | Title found | Status |
|---|---|---|---|
| The Economics of Intelligence | DeepMind Institute essay, 29 Oct 2026 | The Economics of Intelligence: How and when does AGI lead to economic transformation? | OK |
| Organizing Intelligence | arXiv:2611.05417v1, 31 Oct 2026 | Organizing Intelligence | OK |
| An Economy of AI Agents | arXiv:2509.01063 | An Economy of AI Agents | OK |
| Automating Intelligence | none | none | NOT_FOUND |

Two warnings:

- "Automating Intelligence" is probably a misremembered title. We found no record of it, which does not prove that it does not exist.
- `gonzalez2026ideas` is a different Google DeepMind document that is also called "Organizing Intelligence". It must not be cited in place of the companion.

## 4. Synthesis

### Settled

- The essay and companion separate competence from coordination and argue that they have different economic effects. Both are theory or commentary, and neither is peer reviewed (`imas2026economics`, `imas2026organizing`).
- Teams of LLM agents often cost much more than one agent. In `kim2025scaling`, centralised teams used 285% more reasoning turns at a similar mean success rate (0.463 against 0.466, Table 5). In `zettl2026coordinationtax`, a three-role pipeline cost 3.22 times a single call with no accuracy gain (Table 3).
- Agents can lose score through coordination even when each could solve the task alone (`sun2026collabtax`, `yadav2026cooperative`).

### Contested

- **Whether coordination is the main limit.** Several abstracts report that a single agent matches or beats a team at equal budget (`dylan2026equalcost`, `tran2026singleagent`). Others report real gains from teams (`park2026discovery`, `pappu2026selforganizing`). `kim2025scaling` finds that the sign depends on the task: +80.8% for centralised teams on Finance Agent, and losses of 39% to 70% on PlanCraft (Section 4.2).
- **Whether better models coordinate better.** `sun2026collabtax` finds that the loss falls with capability (Fig. 3). `yadav2026cooperative` finds no clear link, but with eight models only (Section 3). The tasks differ: the first is about sharing information, the second about willingness to help.
- **What the scarce factor is.** `catalini2026simple` names human verification instead.
- **How strong the companion's evidence is.** See section 6.

### Missing

- We found no economic model in which a supervisor picks the next AI specialist and pays for that decision.
- We found no test of whether cheaper routing changes how output scales with the number of agents.
- `tomasev2026delegation` names the cost of the delegator's own reasoning but does not measure it (Section 4.3, p. 12).
- Measured routing costs come from systems papers in t2 and t8 (`cheng2026controlflowtax`, `hao2026bigmas`), not from economics.

## 5. Answers to the topic questions

### Q1. What exactly do they claim?

| Item | Quotation | Location |
|---|---|---|
| Competence | "competence, which captures domain-specific capabilities such as robotics, writing, or logical reasoning" | Companion, Section 1, p. 1 |
| Coordination | "coordination, which captures capabilities that allow agents to work better with each other. This might comprise a better understanding of norms, reduced communication costs, reduced agency frictions, and so on." | Companion, Section 1, pp. 1-2 |
| Coordination, in the model | "coordination measures the ability to work with and effectively communicate with other agents" | Companion, Section 3.1, p. 15 |
| Central argument | "Competence sets the level of output per worker at a fixed firm size. Coordination determines what happens to that output as the organization adds more humans or AI agents." | Essay, "Competence sets the level but coordination sets the scale" |
| Consequence | "competence reshapes the economy gradually, whereas coordination abruptly transforms it" | Essay, same section |

The four regimes, from the companion (Section 2.3, p. 8):

- **Minimal AGI** "matches or exceeds average standalone human competence and coordination", without beating the best human on every task or crossing the coordination threshold.
- **Supercompetent AI** "exceeds every human on both tasks while remaining below or at that coordination threshold".
- **Supercooperative AI** "crosses the coordination threshold but does not exceed the best human on every task".
- **ASI** "exceeds every human on both tasks and in coordination, and crosses the increasing-returns threshold".

"Both tasks" refers to the two-task example in Section 2. General definitions are in Section 4.3, pp. 26-27.

The essay describes the same regimes in looser words. It is a public essay, and its page says such pieces "are intended to serve as conversation starters". The companion is a working paper. Its scenarios "are not empirical forecasts" (footnote 1, p. 1).

### Q2. What do they say limits coordination today?

- "While current AI models are beginning to match or exceed human performance across many domains, they are still fairly poor at coordinating." (Companion, Section 1, p. 2)
- "multi-agent AI teams exhibit severe coordination friction along both communication and alignment margins" (Companion, Section 2.3, p. 9)
- Named causes: misalignment between agents, lost context across handoffs and broken verification (Companion, p. 9).
- The essay asks for tests of how well agents divide problems "without duplicating work, share context cleanly across handoffs, and catch rather than compound one another's mistakes" ("Seeing the future").

**Orchestration or routing overhead is not named as a limit.** In the companion, "routing" appears once, for human hierarchies (Section 2.1, p. 4, citing `garicano2000hierarchies`). In the essay, "orchestration" appears once, as a human strength. This rests on a keyword search of both full texts.

### Q3. Do they model our setting?

No. The companion has "a single type of machine" (Section 3.1, p. 16), so there are no AI specialists to choose between. It maps team make-up to output "without specifying an internal hierarchy" (Section 2, p. 14). It has no supervisor agent, no order of steps and no cost per decision.

The nearest parts are the human coordinators in its example and its citation of Garicano. Closer sources are:

- `garicano2000hierarchies`: the cost of matching a problem to someone who can solve it.
- `tomasev2026delegation`: "delegation overhead", which includes "the computational cost of the delegator's reasoning control flow" (Section 4.3, p. 12).
- `hadfield2025economy`: asks who should interact with whom (Section 3.2, p. 10), without a model.

### Q4. Would a faster or cheaper router be progress in their sense?

**Mostly no. A learned router addresses a small and partly different problem.**

- Their measure is how output grows with the number of identical AI copies "at fixed compute per copy" (Companion, Section 8, p. 53). A router that gives equal task success at lower cost does not show a change in that measure.
- Their estimate of AI coordination leaves out speed gains (Companion, footnote 38, p. 52).
- A router decides who acts next. It does not by itself improve shared context, verification or incentives.

There is a limited case for relevance:

- The essay treats the telegraph and railroad as coordination technology because they "raised the speed and fidelity of handoffs" ("How AI differs from humans").
- `ord2026swarm` allows for "new orchestration methods" that raise the scaling exponent ("Implications").
- Under the older definition of coordination as managing dependencies among activities, choosing who acts next does count (`malone1994coordination`).

To claim progress in the authors' sense, we would need to vary the number of agents and show better scaling. Our testbed has a fixed set of agents, so it cannot show this. We should not use "supercooperative", or say that we improve coordination in their sense.

### Q5. Is coordination, not competence, the limit?

| Position | Evidence |
|---|---|
| For | `sun2026collabtax`, `yadav2026cooperative`; from abstracts, `davidson2025gap` and `bertalanic2026ringelmann`; weaker, `ord2026swarm` (vendor charts) |
| Mixed | `kim2025scaling`: mean change of -0.3% with a very wide interval, and strong dependence on task |
| Against, or a different limit | `gao2025whynotboth` (benefit of teams shrinks as models improve), `park2026discovery` (advantage grows with team size), `catalini2026simple` (verification) |
| Coordination often not needed | `ju2026avoidable`: 73.8% of 65 workflows need none for correctness (Table 1) |

The claim is a useful framing. It is not an established result.

### Q6. Draft Introduction sentences

1. "Imas, Koh and Legg separate the competence of individual agents from coordination, the capability that lets agents work better with each other." Source: companion, Section 1, pp. 1-2.
2. "They argue that current AI models are 'still fairly poor at coordinating'." Source: companion, Section 1, p. 2. Describe it as a working paper.
3. "In a controlled study of 260 configurations, centralised teams used 285% more reasoning turns than a single agent and reached a similar mean success rate (0.463 against 0.466)." Source: `kim2025scaling`, Table 5, p. 20.
4. "We study one narrow part of this problem, which is the cost of deciding which agent acts next." Source: our scope. `tomasev2026delegation`, Section 4.3, p. 12, supports treating this as a cost.

Recommended limit, to follow directly: "We do not address shared context, verification or incentives." Source for these as parts of coordination: companion, pp. 1-2 and p. 9.

## 6. Cautions when citing the companion's evidence

The companion's summary of the multi-agent evidence (Section 2.3, p. 9) is selective. Cite the original papers.

- **Failure rates of 41 to 87%.** The companion puts these down to misalignment, lost context and broken verification. In `cemri2025mast`, the largest group of failures is system design (44.2%), then inter-agent misalignment (32.3%) and verification (23.5%) (Figure 1).
- **Errors amplified 17.2 times.** In `kim2025scaling` this is a trace-level figure for independent agents. Task-level amplification is about 1.1 to 1.3 (Section 3.1, p. 8), and error amplification was not significant in the regression (p = 0.658, Section 4.3).
- **Losses of 39 to 70%.** These are for one planning benchmark. The companion does not mention the 80.8% gain on Finance Agent.
- **Scaling exponent of 0.48 to 0.68.** This comes from one blog post that reads values from a vendor's launch charts (`ord2026swarm`).

## 7. Threats to our novelty

- None of the works read in full chooses the next agent from a predicted latent state. This topic was not a search for such work; see t9.
- `kim2025scaling` already suggests "capability-aware task routing" and "distilled coordinator models" (Limitations, p. 26). The general idea of a cheap learned coordinator is not ours.
- `cheng2026controlflowtax` (t2, t8) already measures the control step and replaces an LLM router.
- `ju2026avoidable` and `zettl2026coordinationtax` invite the question of why a supervisor is needed at all. A single-agent baseline and a fixed-order baseline would help to answer it.
- In `zettl2026coordinationtax`, a zero-shot LLM router was cheap but lost 22.5 points of accuracy against the strong single call (Table 3). Cost must be reported together with task success.

## 8. Limits of this search

- Appendices A to D of the companion were only searched or read in part. Appendix E was read.
- 27 of the 36 documents were not read in full. Most were read as abstracts, a few with selected passages. For `shahidi2025coasean` only the title page data was read.
- Citations of the companion could not be listed, because Semantic Scholar refused the request. No published critique was found, but the paper is only two months old.
- Three classic economics papers were checked through Crossref and their abstracts, not their full text. Read `garicano2000hierarchies` before relying on it.
- Code repositories were opened as listings only. No code was run.
