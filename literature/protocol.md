# Literature review protocol

Version 1.0. Fixed on 2026-12-27, before any search was run. Later changes are appended under "Amendments" with a date and a reason.

## 1. Purpose

Establish what is already known about the research question in `MASTER_PROMPT.md` section 1, before any design decision is made:

> Can a small model trained with a JEPA objective on workflow traces make multi-agent orchestration faster and cheaper without losing task success, and does the JEPA objective do better than simpler learned routers?

The review must answer four things:

1. Is the gap already filled? Has anyone routed between LLM agents from a predicted next-state embedding, or trained a JEPA-style model on agent traces or event logs?
2. Which competitors have runnable code, and on which benchmarks?
3. Which public task benchmark, trace datasets and event-log labels should the experiments use?
4. Which evaluation practices (variance, cost, latency, floor baselines, leakage control) does a credible study need?

## 2. Topics and owners

One reviewer per topic. Each reviewer owns exactly two files and writes nowhere else.

| Slug | Topic | Files owned |
|---|---|---|
| `t1_routing` | Learned routing and orchestration for LLM multi-agent systems | `literature/topics/t1_routing.{csv,md}` |
| `t2_benchmarks` | LLM routing benchmarks and candidate task benchmarks for the testbed | `literature/topics/t2_benchmarks.{csv,md}` |
| `t3_latent_comm` | Latent and non-text agent communication | `literature/topics/t3_latent_comm.{csv,md}` |
| `t4_jepa` | JEPA and latent world models | `literature/topics/t4_jepa.{csv,md}` |
| `t5_ma_world_models` | Multi-agent world models and world models for LLM agents | `literature/topics/t5_ma_world_models.{csv,md}` |
| `t6_process_mining` | Predictive process monitoring and self-supervised learning on event sequences | `literature/topics/t6_process_mining.{csv,md}` |
| `t7_traces` | Agent trace datasets and failure analysis | `literature/topics/t7_traces.{csv,md}` |
| `t8_eval_method` | Evaluation methodology for agent systems | `literature/topics/t8_eval_method.{csv,md}` |

The manager merges the topic files into `literature/matrix.csv`, removes duplicates by identifier, and writes `review.md` and `novelty.md`.

## 3. Sources

- arXiv: the API at `https://export.arxiv.org/api/query` for metadata, `https://arxiv.org/abs/<id>` and `https://arxiv.org/html/<id>` or the PDF for full text.
- Semantic Scholar Graph API (`https://api.semanticscholar.org/graph/v1/`) for forward citations and reference lists. OpenAlex (`https://api.openalex.org/`) as a fallback.
- OpenReview (ICLR, NeurIPS, ICML, TMLR decisions and reviews).
- ACL Anthology.
- DBLP (venue and author-list confirmation).
- Crossref (`https://api.crossref.org/works/<doi>`) for DOIs.
- Google Scholar, through general web search only (it has no API).
- Papers with Code, or its successor pages on Hugging Face if the original site is no longer served. Record which was used.
- GitHub and Hugging Face (code, datasets, licences, last-commit date).
- Publisher sites (Springer, IEEE, ACM, Elsevier, MDPI) and 4TU.ResearchData.

## 4. Date range

Primary screening: 1 January 2019 to 27 December 2026. Older foundational papers found by backward snowballing are allowed and marked `foundational` in `notes`.

## 5. Search strings

Run each string on arXiv and on a general web search. Add variants as needed and list every string actually used in the topic `.md` file.

**t1_routing**
- "multi-agent" AND ("router" OR "routing" OR "orchestrat*") AND ("LLM" OR "language model") AND ("learned" OR "learning to")
- "agent selection" OR "next speaker selection" OR "speaker selection" multi-agent LLM
- "supervisor" agent routing overhead latency
- "embedding" router "fallback" multi-agent workflow
- "small language model" router multi-agent
- "cost-effective" OR "budget-aware" multi-agent system topology routing
- names: MasRouter, Symphony-Coord, SkillOrchestra, WorkflowOps, ProgRouter, MeterRouter, AgentBalance, EvoRoute, AOrchestra, Conductor, Switchyard, semantic-router, GPTSwarm, AFlow, G-Designer, AgentPrune, DyLAN, MaAS

**t2_benchmarks**
- "LLM routing" benchmark; "router benchmark"; RouterBench; RouteLLM; LLMRouterBench; TwinRouterBench
- "routing" "multi-agent" benchmark "optimal path" OR "ground truth route"
- "random router" OR "random baseline" LLM routing "fail to beat" OR "does not outperform"
- multi-agent benchmark supervisor specialists tasks (GAIA, AssistantBench, tau-bench, SWE-bench, MultiAgentBench, WorkArena, AppWorld)

**t3_latent_comm**
- "latent communication" OR "latent collaboration" multi-agent LLM
- "hidden state" OR "embedding" communication between language model agents; "non-text" OR "beyond tokens"
- "continuous" thought multi-agent; "activation" communication LLM agents; KV-cache sharing agents

**t4_jepa**
- "joint-embedding predictive architecture" OR "JEPA"
- JEPA AND ("sequence" OR "time series" OR "tabular" OR "language" OR "text" OR "discrete" OR "event")
- "representation collapse" JEPA OR "self-distillation" theory; VICReg; SIGReg; LeJEPA; BYOL without negatives
- "latent world model" planning (DINO-WM, TD-MPC2, Dreamer, V-JEPA 2)
- "action-conditioned" JEPA; JEPA planning; JEPA "linear probe" label efficiency

**t5_ma_world_models**
- "world model" AND "multi-agent" (reinforcement learning)
- "world model" AND ("LLM agent" OR "web agent" OR "workflow" OR "tool use")
- JEPA multi-agent; "collective state" prediction
- "predict" "next state" agent trajectory embedding; "trajectory" "world model" agents latent

**t6_process_mining**
- "predictive process monitoring" AND ("self-supervised" OR "pre-training" OR "pretraining" OR "contrastive" OR "masked")
- "predictive process monitoring" transformer; "next activity prediction"; "outcome prediction" BPIC
- "event log" "foundation model" OR "representation learning"
- "event sequences" self-supervised (CoLES, banking transactions, temporal point process pretraining)
- "predictive process monitoring" benchmark leakage OR "data leakage" OR split bias; "concept drift"
- BPI Challenge 2012; BPI Challenge 2017; outcome-oriented predictive process monitoring benchmark
- JEPA "event log" OR "process mining"

**t7_traces**
- "multi-agent" failure taxonomy OR "failure attribution" OR "failure analysis" LLM
- agent trace dataset OR "trajectory dataset" annotated failures; MAST; Who&When; AEGIS; TRAIL
- "anomaly detection" agent trajectories OR "agent traces"; "error localization" agentic
- agent observability traces OpenTelemetry dataset

**t8_eval_method**
- agent evaluation variance OR "error bars" OR "run-to-run" OR reproducibility LLM
- "AI agents that matter" cost; cost-controlled agent evaluation; Pareto cost accuracy agents
- latency OR "wall-clock" multi-agent orchestration overhead; supervisor overhead tokens
- "statistical" evaluation language models "error bars" paired; non-inferiority machine learning
- LLM "peer review" bias AI-generated papers; LLM reviewers score
- pre-registration machine learning research

## 6. Inclusion and exclusion

Include a paper if it does at least one of:

- proposes or evaluates a method that decides which agent, model or tool acts next in an LLM system;
- provides a benchmark, dataset or trace corpus usable to train or test such a method, or to detect failures in agent runs;
- proposes, analyses or applies JEPA or a closely related latent-prediction objective (BYOL, data2vec, latent world models), especially on sequences, discrete events, language or multi-agent settings;
- addresses predictive process monitoring on event logs with learned representations, or self-supervised learning on event sequences;
- gives evidence about how to evaluate agent systems (variance, cost, latency, baselines, leakage, statistics).

Exclude:

- pure prompt-engineering papers with no routing, representation or evaluation content;
- vision-only JEPA applications with no methodological point that transfers (keep the foundational ones);
- network routing, vehicle routing and other unrelated senses of "routing";
- items with no retrievable abstract;
- non-English papers.

Excluded papers that were screened are still recorded, with `relevance = 0` and the reason in `notes`.

## 7. Screening procedure

Two depths, recorded in `read_depth`:

- `abstract`: the reviewer opened the abstract page in this session and filled title, authors, year, venue, identifier, url, relevance and relation. Other fields may be empty.
- `full`: the reviewer opened the full text (arXiv HTML or PDF, publisher PDF, OpenReview PDF) in this session and filled every field. `headline_result` must quote or closely paraphrase a result from the body of the paper, and `result_location` must give the section, table or figure it came from.

Nothing is written from memory. Every row has a `url` that the reviewer opened in this session. A field that could not be established is left empty; it is never guessed.

Snowballing: for each seed, check its reference list (backward) and its citing papers through Semantic Scholar, OpenAlex or "cited by" (forward). Record which seeds were snowballed in the topic `.md` file.

## 8. Metadata verification

- Every row with an arXiv ID or DOI is resolved against the arXiv API, Crossref, the ACL Anthology, OpenReview, DBLP or the publisher page. `metadata_source` names which.
- `verified` takes one of: `OK` (title, first author and year match the source), `MISMATCH` (the identifier resolves to a different paper; give the actual title in `notes`), `NOT_FOUND` (the identifier or paper could not be found), `UNVERIFIED` (not checked).
- Seed items from `MASTER_PROMPT.md` section 4 are never corrected silently. If a seed ID resolves to a different title, or a seed paper cannot be found, the row says so.
- The manager re-resolves every identifier in the merged matrix by script and spot-checks a sample of `full` rows against their sources.

## 9. Record schema

Topic CSV files are UTF-8, comma-separated, written with a CSV library so that quoting is valid. Columns, in this order:

| Column | Content |
|---|---|
| `key` | Short unique key, for example `yue2025masrouter` |
| `title` | Exact title from the metadata source |
| `authors` | Semicolon-separated, family name last, as in the source; "et al." allowed after the first six |
| `year` | Year of the version described |
| `venue` | Conference or journal if published; otherwise `arXiv` |
| `identifier` | `arXiv:XXXX.XXXXX`, `doi:...`, or a URL when neither exists |
| `url` | The page opened |
| `topic` | Topic slug |
| `read_depth` | `abstract` or `full` |
| `metadata_source` | `arxiv_api`, `crossref`, `acl_anthology`, `openreview`, `dblp`, `publisher_page`, `github`, `huggingface` |
| `verified` | `OK`, `MISMATCH`, `NOT_FOUND`, `UNVERIFIED` |
| `method` | One or two sentences |
| `data` | Datasets or benchmarks used |
| `baselines` | Baselines compared against, including whether random or static baselines were included |
| `metrics` | Metrics reported |
| `headline_result` | Main result, from the body of the paper for `full` rows |
| `result_location` | Section, table or figure |
| `code_link` | URL of code or data, or empty |
| `code_checked` | `yes: <what exists, licence, last commit>` or `no` |
| `relation_to_project` | How it bears on our question |
| `relevance` | 3 closest work or direct competitor; 2 relevant; 1 background; 0 excluded |
| `notes` | Anything else, including `foundational`, exclusion reason, caveats |

## 10. Targets

At least 150 papers screened by abstract and at least 50 read in full, counted after duplicates are removed. Per-topic minimum: 25 screened and 8 read in full; `t1_routing` 35 and 12.

## 11. Known limitations of this protocol

- Screening is done by LLM agents, one per topic, with no second independent screener.
- Google Scholar is reached only through general web search, so coverage is not exhaustive.
- "Read in full" means the full text was retrieved and the fields were extracted from it. It is not a substitute for a specialist's reading.
- Many relevant papers are preprints without peer review. Venue is recorded so that this is visible.

## Amendments

- **2026-12-27, gap-filling pass (`t9_gapfill`).** arXiv keyword search was rate-limited (HTTP 429) for all eight reviewers in the first pass. A ninth reviewer repeated the section 5 searches against the arXiv API and OpenReview once the limit cleared, and read items the first pass had listed but not opened.
- **2026-12-27, new topic `t10_econ_coordination`.** Added at the author's request after the first pass. Scope: the economics of AI coordination as motivation for the study, starting from "The Economics of Intelligence" (Imas, Koh and Legg, Google DeepMind, 2026) and its companion paper "Organizing Intelligence", which the author named as the inspiration for the project. Search strings: "economics of intelligence" coordination competence AGI; "organizing intelligence" AI agents firm; "economy of AI agents"; coordination cost multi-agent LLM economics; "supercooperative". Inclusion: works that argue or measure that coordination between AI agents, not individual competence, limits what agent systems can do. Files: `literature/topics/t10_econ_coordination.{csv,md}`. This topic supplies motivation only. It does not change any hypothesis or analysis in `PREREGISTRATION.md`.
