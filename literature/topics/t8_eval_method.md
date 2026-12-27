# t8_eval_method: evaluation methodology for agent systems

Search date: 2026-12-27. Keys in backticks refer to `t8_eval_method.csv`.

68 items screened, 33 with fields extracted from the full text (`full`), 2 excluded. For many `full` rows the reading was targeted at the sections that answer the topic questions, not end to end.

## 1. Search strings and sources

**Web search**, by theme (wording shortened):

- LLM reviewers rate LLM-generated papers higher than human papers; AI Scientist LLM reviewer inflated scores; human peer review of AI-generated papers, ACL 2026 and Agents4Science; Agents4Science AI against human scores
- multi-agent orchestrator or supervisor share of tokens; multi-agent serving characterisation, fraction of wall-clock time; coordination overhead, token consumption by role; orchestrator agent percent of total tokens; "control-flow" decisions share of latency
- run-to-run variance in agentic benchmarks
- LLM routers fail to beat random or best single model; multi-agent orchestrator with a random agent selection baseline
- llama.cpp or MLX nondeterminism at temperature 0; wall-clock benchmarking and thermal throttling on Apple silicon
- pre-registration in machine learning, workshop
- non-inferiority or equivalence testing for LLMs; "non-inferiority margin" success rate routing; paired bootstrap, cluster, Holm

**arXiv API** strings that returned an answer:

- `abs:"non-inferiority" AND abs:"language model"`
- `abs:"LLM reviewers" AND abs:"papers"`
- `ti:"pre-registration" AND abs:"machine learning"`
- `abs:"nondeterminism" AND abs:"inference" AND abs:"greedy"`
- `abs:"orchestration overhead" AND abs:"multi-agent"`
- `abs:"supervisor" AND abs:"multi-agent" AND abs:"latency" AND abs:"LLM"`
- `abs:"random" AND abs:"router" AND abs:"multi-agent" AND abs:"LLM"` (0 hits)
- `abs:"agent" AND abs:"variance" AND abs:"repeated runs" AND abs:"LLM"`

`ti:"error bars" AND abs:"language model"` failed with a rate-limit error and was not rerun. A first batch of 11 strings returned nothing because the connection hung; part of it was rerun as listed above.

**Other sources:** Semantic Scholar API (citations), Crossref, PubMed, ACL Anthology, PMLR, GitHub API (repository existence, licence and last push only), llama.cpp documentation, one company blog.

## 2. Snowballing

Semantic Scholar citation lists, up to 500 results per paper, with titles filtered by keyword.

- Forward: `miller2024errorbars` (313 results), `kapoor2024agentsmatter` (440), `bjarnason2026randomness` (35), `li2025llmreval` (14), `hao2026bigmas` (7).
- Backward: `bjarnason2026randomness` (36), `lu2026plateau` (77), `li2025llmreval` (45).

The most important find, `cheng2026controlflowtax`, came from the forward pass on `kapoor2024agentsmatter`. Keyword search had missed it.

## 3. Seed verification

The brief gives no fixed seeds for this topic, so there is nothing to correct. Every item was found by search and its record opened.

| Outcome | Items |
|---|---|
| OK | 68 |
| MISMATCH | 0 |
| NOT_FOUND | 0 |

`metadata_source` shows how each was checked. Fourteen arXiv items were checked on the arXiv abstract page only, because the API kept returning rate-limit errors (HTTP 429). Conference venues marked "per arXiv comments" are the authors' statements and were not checked against proceedings.

## 4. Synthesis

**Settled.** A single run is not enough. On SWE-Bench-Verified, ten repeats of the same agent span 2.2 to 6.0 points (`bjarnason2026randomness`, Table 1). On a single machine-learning task, three-run comparisons put the weaker pairing ahead 28 to 44 percent of the time (`delarubia2026identical`, Section 1). Temperature 0 does not remove this variation.

Two sources of uncertainty must be kept apart. One is run-to-run noise on fixed tasks. The other is the choice of tasks. `bjarnason2026randomness` sizes only the first. `miller2024errorbars` handles both, and shows that adding repeats has limited value once task variance dominates. For our design, more tasks help more than more repeats.

Cost belongs beside accuracy. Simple baselines matched complex agents on HumanEval at lower cost (`kapoor2024agentsmatter`, Figure 1). The most expensive model reached the accuracy-cost frontier on only 1 of 9 benchmarks (`kapoor2025hal`, Section 4). Dollar and token frontiers differ, so both need reporting.

Routers are hard to tell apart, and simple ones do well. Nearest-neighbour routing scores 76.95% against 77.01% for the best of 21 routers (`lu2026plateau`, Table 1). A commercial router scores below random selection in one benchmark (`li2026llmrouterbench`, Table 12). With small open models, no gain over the best fixed model could be certified on any of four datasets (`shihab2026opportunity`, Table 2). These studies route queries to models, not steps to agents, so the transfer to our setting is an assumption.

**Contested.** How much routing costs in a multi-agent system depends on the workload. Two measurements exist. `cheng2026controlflowtax` finds control decisions take 42.5% of cost and 66.5% of input tokens but only 19.4% of elapsed time. `hao2026bigmas` finds 16.9% to 25.2% of tokens. Neither uses local models. The gap between token share and time share matters most for us: input tokens are processed faster than output tokens are generated, so a router call that reads much and writes little costs many tokens and little time. If the 19.4% carried over, a free and perfect router could cut elapsed time by at most about a fifth, unless it also shortened the workflow.

Whether coordination helps at all with small models is also contested. `yagubyan2026sampling` ran a 3B model in Ollama and found that sampling one model several times beat debate, critique and planner-executor workflows at matched cost. Its agents share one model and its tasks need no tools, so it does not settle the case for tool-using specialists. It does mean that beating an LLM supervisor is a weak result if a single agent beats both.

Whether LLM reviewers favour LLM-written papers is contested. A simulation says yes (`li2025llmreval`). A study of over 125,000 paper-review pairs attributes the pattern to general leniency towards weaker papers (`sharma2026llmfavor`).

**Missing.** No study found reports:

1. the wall-clock share of routing for local open-weight models;
2. a pre-registered non-inferiority test of a learned router against an LLM supervisor on task success;
3. determinism of MLX or llama.cpp on Apple silicon at temperature 0, in a peer-reviewed source;
4. agent-level routing compared with random, static, nearest-neighbour and oracle baselines together, on real tasks with intervals.

**What this means for our idea.** The evidence is unfavourable in three ways. The time available to save may be small. Simple baselines may match a learned latent model. And an experiment of ordinary size will probably be unable to show non-inferiority. `levy2026tabagent` illustrates the last point. It replaced an LLM decision step with a trace-trained classifier and reported a difference of -2.1 points, but with 24 tasks the interval runs from -18.8 to +16.7 (Table 3). That result is compatible with a large loss. The method was also not latent prediction: gradient-boosted trees on trace features were enough to build it. A JEPA router must therefore beat that baseline to justify its complexity.

A negative result would still be informative if the design can detect one. That requires fixing the margin, the baselines and the sample size before data collection, and reporting "inconclusive" separately from "inferior".

## 5. Answers to the topic questions

### Q1. Variance, error bars and number of runs

- Treat the task as the unit of analysis. Average the repeats within each task, then compute a paired difference per task (`miller2024errorbars`, Equations 7 to 9).
- Report the interval of the difference, not only two separate intervals.
- For run-level comparison on a fixed task set, detecting 2 points takes about 9 runs per arm and 1 point about 36, at a run SD of 1.5% (`bjarnason2026randomness`, Table 2).
- Three to five repeats per task is a reasonable compromise when tasks are the scarce resource. This is our inference from Miller's variance formula, not a published rule.
- Report pass@1 as primary and pass^k as a reliability measure (`bjarnason2026randomness`; `milletari2026hierarchical`, abstract only).
- Train the router with several seeds and report the spread (`bouthillier2021variance`, abstract only).

### Q2. Cost, latency and Pareto analysis

- Give input, output and cached tokens as well as money; prices change (`kapoor2024agentsmatter`, Section 4). A pre-registered study reports that ignoring cache accounting reverses conclusions (`reischl2026sixpitfalls`, abstract only).
- Do not infer latency from tokens. One monitoring agent cut tokens by 29.68% and raised latency by 37.27% (`lin2025supervisoragent`, Tables 6 and 7).
- Latency follows the longest chain of dependent calls, while cost adds over all calls (`shi2026lamas`). On one laptop running one call at a time, the two are closer together. That is our inference.
- `kapoor2025hal` withheld latency because parallel runs and rate limits distorted it. A local serial testbed avoids that problem.

### Q3. Share of the supervisor or orchestration step

| Key | Quantity | Value | Location | Usable as our routing share? |
|---|---|---|---|---|
| `cheng2026controlflowtax` | Control decisions, share of cost | 42.5% | Section 1 | Partly: includes completion checks |
| `cheng2026controlflowtax` | Same, input tokens | 66.5% | Section 1 | Partly |
| `cheng2026controlflowtax` | Same, elapsed time | 19.4% | Section 1 | Partly; hosted models |
| `hao2026bigmas` | Orchestrator routing, share of tokens | 16.9% to 25.2% | Section IV-E, Figure 7 | Yes for tokens; no time given |
| `lin2025supervisoragent` | Monitoring agent, share of tokens | about 15.45% | Overhead analysis | No: not a router |
| `kim2025scaling` | Centralised overhead against one agent | 285% | Table 5 | No: whole coordination cost |
| `salim2026tokenomics` | Code review phase, share of tokens | 59.4% | Finding 1 | No: a phase, not a supervisor |

Only one elapsed-time share was found. We must measure our own before building the router.

### Q4. Routers that fail to beat random or static baselines

"Often" is supported for *best single model or simple baselines*. It is not supported for *random*.

- **Below random:** OpenRouter, 49.67 against 53.45 (`li2026llmrouterbench`, Table 12). The averages cover different numbers of datasets. This is one commercial system.
- **Equal to random on success:** 96.65% against 96.46%, with tokens reduced to 0.72x (`hosseini2026rederef`, Table 1). This is the only agent-level case found with real LLM agents. Retries make success saturate.
- **No certified gain over the best fixed model:** `shihab2026opportunity`, Table 2.
- **Simple rules capture most of the gain:** a task-type lookup recovers 21 of 29 routable items, in-sample (`lee2026tasktype`, Section 4.1).
- **Static beats random on quality with poor selection accuracy:** 0.751 against 0.697 (`agrawal2025metaorch`, Table 3; simulated agents). Selection accuracy is therefore not a safe primary metric.
- **Counter-evidence:** learned routers beat random clearly in `li2025knn` (Table 2), and several beat the best single model in `li2026llmrouterbench` (Section 4).

### Q5. The claim about LLM reviewers

**Not supported as worded.** It joins three statements with different support.

| Part | Support |
|---|---|
| LLM reviewers are too generous | Good, but model-dependent. +1.16 points on average (`zhu2025reviewer`, Section 4.1); 7.3 and 6.1 against 4.3 (`baumann2026stop`, Section 3.5). At Agents4Science the three models' means ranged from 2.30 to 4.23 on a 1-6 scale (`bianchi2025agents4science`). |
| Specifically to LLM-written papers | Contested. Yes in simulation, +0.14 to +0.33 (`li2025llmreval`, Table 2). In real data the extra generosity appears on ICLR 2025 (+0.625) but not on accepted ICLR papers, NeurIPS or ICML (`sharma2026llmfavor`, Table VIII). Those papers are LLM-assisted, not LLM-written. |
| A complement, not a substitute | A recommendation, not a measured finding. Argued in `baumann2026stop`; consistent with correlated errors in `wei2026echoes` (abstract only). `lu2024aiscientist` claims near-human reviewer performance. |

Suggested wording: "Several studies find that LLM reviewers score papers more leniently than human reviewers, especially weaker papers. Evidence that they specifically favour LLM-written papers is mixed. We therefore treat LLM review as a complement to human review, not a substitute."

### Q6. Statistical methods for our design

- **Primary test:** non-inferiority of success rate against the LLM supervisor, margin fixed in advance. For one binary outcome per task and arm, use the paired score test and interval of `tango1998equivalence`. With several repeats per task, use a paired bootstrap that resamples tasks and keeps all their repeats together. `hossain2026agreement` (Appendix J) is a template: fixed margin, one-sided 95% bound, 20,000 resamples. There the router failed 22 of 24 comparisons.
- **Clustering:** if tasks come from templates or share documents, cluster at that level. Clustered errors can be three times larger (`miller2024errorbars`, Table 4).
- **Multiplicity:** name a few contrasts in advance and apply Holm. In one study, 5 of 15 pairs were significant uncorrected and 3 after correction (`reyes2026multiple`, Section 5.2).
- **Best static baseline:** choose it on training or validation tasks. Choosing it on the test tasks invalidates the paired test (`shihab2026opportunity`).
- **Sample size:** our own calculation, using Miller's Equation 9 with that paper's illustrative variances (1/9 between tasks, 1/6 within task per arm), one-sided 5%, 80% power, and a true difference of zero:

| Tasks | 1 repeat | 3 repeats | 5 repeats | 10 repeats |
|---|---|---|---|---|
| 100 | 16.6 points | 11.7 | 10.5 | 9.5 |
| 200 | 11.7 | 8.3 | 7.4 | 6.7 |
| 300 | 9.6 | 6.8 | 6.1 | 5.5 |
| 500 | 7.4 | 5.2 | 4.7 | 4.2 |

The entries are the smallest margin that can be tested. A 5-point margin with 3 repeats needs about 550 tasks. Pilot variances must replace the illustrative ones.

### Q7. Pre-registration

Precedents:

- the NeurIPS pre-registration workshop (`albanie2022preface`);
- a two-phase protocol for predictive modelling (`hofman2023prereg`);
- recent LLM studies that fixed their rules first (`hossain2026agreement`, `yagubyan2026sampling`, `zhu2026clean`, `reischl2026sixpitfalls`).

Recommended contents, following `hofman2023prereg`, Table 1:

- **Before training:** question, outcome, features, data and splits, transformations, metrics with thresholds, baselines.
- **Before touching the test set:** final model, seeds and tuning budget, any earlier access to test data, secondary analyses, changes to the plan.

We should add: the non-inferiority margin and its reason, the sample size and stopping rule, exclusion rules for crashes and timeouts, exact model and runtime versions, and the wording for an inconclusive result. `chen2026patching` (abstract only) covers how to record repairs. The user study in `hofman2023prereg` had six participants, so evidence that pre-registration improves results is weak.

### Q8. Local nondeterminism and wall-clock timing

**Nondeterminism**

- Temperature 0 does not guarantee identical output. Accuracy ranged by 5 to 15% over ten runs on some tasks (`atil2024nondeterminism`, Section 7.1; hosted models).
- Batch size, hardware and precision matter. The SD of greedy accuracy across 12 configurations reached 9.15% in BF16 and was near zero in FP32 (`yuan2025nondeterminism`, Table 3; NVIDIA hardware).
- In llama.cpp the prompt cache is on by default, and its documentation warns of nondeterministic results (`llamacpp2026server`).
- A serial single-user server removes the batching cause in principle (`he2025nondeterminism`, a blog). We should confirm this by repeating a fixed prompt set and reporting the share of identical outputs.

**Timing**

- Heat: a phone lost 41.5% of peak throughput over 20 iterations (`tummalapalli2026edge`). The size will differ on a laptop. Interleave the arms in random order so heat affects them equally, and stay on mains power.
- Runtime: throughput on an M2 Ultra ran from 20-40 tokens/s in Ollama to about 230 in MLX (`rajesh2025applesilicon`, Figure 1). Use one runtime for all arms. This paper has internal inconsistencies, listed in the CSV.
- Cache: a supervisor prompt that repeats earlier context benefits from prefix reuse. Report cold and warm results separately, or the LLM supervisor will look slower than it is.
- Model swaps: if the supervisor uses a different model from the workers, 24 GB may force reloading. Report load time separately. This is our inference.
- Trajectories: identical requests differed by 12.9 LLM calls on average between two runs (`wang2026xperf`, Section on Figure 3). Measure routing time per decision and also end to end.
- Exclude warm-up runs, log prefill, decode and tool time separately, disable background indexing and backup, and report medians and tails.

## 6. Threats to our novelty

1. **`cheng2026controlflowtax` (high).** It measures the control share and replaces the LLM chooser with a specialised non-generative decision model, cutting cost by 40.5% to 49.6% across four tasks. We cannot claim to be first to replace the LLM routing step or to measure its share. Left open: a hosted proprietary model, no random or learned-router baselines, no quality-equivalence test, one three-step workflow, no next-state prediction.
2. **`levy2026tabagent` (high).** A classifier trained on an agent's own traces replaces LLM decision heads, including sub-agent routing. Left open: no latent dynamics, and no adequately powered non-inferiority result.
3. **`yagubyan2026sampling` (medium, to the premise).** Multi-agent coordination with small local models may not be worth optimising.
4. **`hosseini2026rederef` (medium).** A light probabilistic router replaces LLM delegation and is compared with random selection.
5. **`shi2026lamas` (low to medium).** A small network controls orchestration to reduce latency.

What appears unclaimed within this topic's search: a JEPA-type next-state objective for routing, tested on local models against random, static, nearest-neighbour and trace-classifier baselines with a pre-registered non-inferiority margin. Topics on routing and JEPA must confirm the first part.

## 7. Limits of the search

- The arXiv API was rate-limited for much of the session, so its searches are narrower than planned. Semantic Scholar results were filtered by title keyword, which can miss papers.
- Many sources are 2026 preprints without peer review. Several headline numbers rest on one study.
- Papers were read by one reviewer with extracted text. Figures were not digitised; `kohle2026manufacturing` may hold a per-agent token share in a chart that was not read off.
- `rajesh2025applesilicon` was read to page 8 only.
- Code was not run or inspected. "Checked" means the repository, its licence and last push were looked up. The `cheng2026controlflowtax` repository returned 404.
- Non-inferiority methods come mainly from the LLM literature plus one medical-statistics paper. A statistician should check the final design.
- No search was made of paywalled systems or operations-research venues.
