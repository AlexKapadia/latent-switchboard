# t7_traces: agent trace datasets and failure analysis

Date of search: 2026-12-27. 59 papers screened, 22 of them with full text retrieved and fields extracted from it. Keys refer to `t7_traces.csv`. Items marked "my profile" are counts I made from the public files, not published results; they are quick checks and should be repeated before use.

## Search strings and sources

- **arXiv API, five queries that ran:** failure attribution + agent; multi-agent + failure taxonomy + LLM; anomaly detection + trajectories + LLM agents; agent traces + dataset; OpenTelemetry + agent. One `id_list` batch returned 39 records.
- **arXiv API, four queries that never ran (HTTP 429):** "next agent" + multi-agent; JEPA + LLM agents; agent traces + process mining; latent trajectory + world model. Web searches replaced them.
- **Web search (standard mode), about 18 queries:** AEGIS trajectories; Who&When licence and label noise; anomaly detection on multi-agent traces; one-class detection on successful trajectories; traces with successful and failed runs; next-agent or next-speaker prediction; JEPA and latent prediction error on agent traces (twice); process mining on agent traces; next-step embedding prediction; TraceElephant, Who&When Pro, AgentForesight, PrefixGuard and MAADBench releases; orchestrator traces with success labels.
- **Other sources:** arXiv abstract and HTML pages, ACL Anthology, Hugging Face and GitHub APIs, Semantic Scholar citations.

## Seeds snowballed

- **Forward (Semantic Scholar, filtered by title):** Who&When (298 citing papers), TRAIL (147), AEGIS (28), MASC (15). MASC was found through the AEGIS citations; ProMAS, AgentSoV and FABLoc through the MASC citations.
- **Forward, failed:** MAST, OAT and Dubey 2026 (rate limited).
- **Backward:** reference lists or comparison tables of `dubey2026realtime`, `ma2026maadbench` and `wang2026survey`.

## Seed verification

| Identifier | Title in the brief | Title found | Status |
|---|---|---|---|
| arXiv:2503.13657 | Why Do Multi-Agent LLM Systems Fail? | Same (`cemri2025mast`); MAST-Data exists at the given URL | OK |
| arXiv:2505.08638 | TRAIL: Trace Reasoning and Agentic Issue Localization | Same (`deshpande2025trail`) | OK |
| AEGIS, no identifier given | about 9,500 trajectories, six frameworks | arXiv:2509.14295, Aegis: Automated Error Generation and Attribution for Multi-Agent Systems (`kong2025aegis`) | OK, source identified. Paper says 9,533; current release has 9,034 rows |
| Who&When, no identifier given | 184 failure logs | arXiv:2505.00212, Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems (`zhang2025whowhen`) | OK, source identified; 184 confirmed |

No seed was `MISMATCH` or `NOT_FOUND`.

## Synthesis

**Settled**

- *Locating the decisive step is hard for LLM judges.* On Who&When, all-at-once judging scores below random on algorithm-generated logs (12.50% against 19.06%, `zhang2025whowhen` Table 1). Best joint accuracy on TRAIL is 18% on GAIA and 5% on SWE-Bench (`deshpande2025trail` Table 1). Newer methods do better: 50.0% step accuracy on Who&When (`zhang2026duotrace` Table 1).
- *Models of normal runs are an established way to detect failures.* Published versions include one-class latent dynamics (`yeh2026oat`), next-step embedding prediction (`shen2025masc`), latent next-state prediction (`zhu2026fabloc`), state-space models (`zhang2026agentsov`), echo-state networks (`dubey2026realtime`), autoencoders (`solomon2025lumimas`, `zhang2026duotrace`) and automata (`cho2026automata`).
- *Simple sequence models are strong.* An automaton equivalent to a bigram reaches 0.934 bits, against 2.439 for unigram and 0.729 for the best learned model (`cho2026automata` Table 2). An order-1 Markov baseline is therefore mandatory.
- *Public labels leak.* A one-step TF-IDF classifier finds 95 to 100% of faulty steps in two Who&When Pro systems (`xu2026auditing` Table 2). Blaming every agent nearly ties GPT-4.1 on AEGIS micro-F1, 49.2 against 50.0 (Table 17). `zhao2026catchbench` makes a similar point at abstract level.

**Contested**

- *Whether prediction error detects failures at all.*
  - For: MASC reports step AUROC of 77.84% and 75.62% on Who&When (Table 1), and OAT reports 0.758 there but only 0.629 in domain (Tables 1 and 2).
  - Against: independent tests find MASC raises false alarms on 74.36% of successful AFTraj-2K runs (`zhu2026fabloc` Table 1). On BFCL, both MASC (5.2%) and OAT (8.4%) fall below random step accuracy (11.7%); on Magentic-One MASC does again (3.7% against 13.6%), while OAT is above it at 27.2% (`zhang2026agentsov` Table 1).
  - Organic failures score AUROC 0.31 to 0.42 for next-step telemetry error (`dubey2026realtime` Sec 1). The best one-class detector on MAADBench reaches 0.70, against 0.88 supervised (`ma2026maadbench` Fig 5).
- *Whether pooled AUROC means anything.* More than 99.93% of pooled pairs compare different tasks. A task-difficulty oracle scores 0.945 pooled and 0.500 within task (`esfandyaridoulabi2026disentangling` Table 2). High pooled results, such as 0.941 in `cho2026automata`, may partly reflect task difficulty. At abstract level, `sherawat2026probing` claims its signal survives difficulty controls.
- *Whether a single decisive step exists.* Only 16.2% of steps flagged by any expert were flagged by all three (`in2026mpbench` Fig 3a). Agreement is moderate in `chen2026traceelephant` (alpha 0.64 for steps, Sec 3.4).

**Missing**

- I found no public dataset with an LLM orchestrator making real choices, both outcomes, repeated runs per task and enough traces per system.
- I found no labels for *misrouted* runs. The "misrouted" half of H5 cannot be tested on any dataset examined here.
- I found no paper that uses next-state prediction on agent traces to choose the next agent. Topic t1 and t5 searches should confirm this.
- I found no paper comparing a JEPA objective with reconstruction or supervised objectives on agent traces.

**Consequences for the design**

1. Pre-register H5 as a within-task test over repeated runs, with task-clustered intervals, and report pooled AUROC only as a secondary figure.
2. Include trivial baselines: run length, position, acting-agent identity, order-1 Markov surprise, Mahalanobis distance and random. MASC and FABLoc are the learned competitors.
3. Score fixed step indices, not fractions of the run. Fractional prefixes leak final length (`esfandyaridoulabi2026disentangling`).
4. Report natural and injected failures separately.
5. Expect a small or null effect. That would agree with much of the independent evidence.

## Answers to the topic questions

### 1. Dataset facts

| Dataset (key) | Source, licence | Size, format | Traces | Frameworks | Agent per step | Run outcome | Step labels | Agreement |
|---|---|---|---|---|---|---|---|---|
| MAST-Data (`cemri2025mast`) | [HF](https://huggingface.co/datasets/mcemri/MAST-Data), CC-BY-4.0 | 202 MB, JSON | 1,642 + 19 human-labelled | AG2, MetaGPT, ChatDev, Magentic, HyperAgent, AppWorld, OpenManus | Only inside raw log text in the records sampled; needs parsing | No field | No; 14 run-level modes from an LLM judge | Human kappa 0.88; judge 0.77 (Table 2) |
| Who&When (`zhang2025whowhen`) | [HF](https://huggingface.co/datasets/Kevin355/Who_and_When), no licence on card; GitHub MIT | 8.7 MB, JSON and parquet | 184 | CaptainAgent/AG2 (126), Magentic-One (58) | Yes; explicit orchestrator choices in 58 | All failed | Yes | Not reported; 15 to 30% uncertain (Sec 3) |
| TRAIL (`deshpande2025trail`) | [HF](https://huggingface.co/datasets/PatronusAI/TRAIL), MIT, gated | 241 MB, OpenTelemetry JSON | 148 | GAIA and SWE-Bench agents | Not checked (gated) | No field seen; 144 contain errors | Yes, per span | Not reported; 5.63% and 5.31% of spans revised (App A.7) |
| AEGIS (`kong2025aegis`) | [HF](https://huggingface.co/datasets/Fancylalala/AEGIS), MIT | 235 MB, JSONL | 9,034 | MacNet, DyLAN, Debate, AgentVerse, SmolAgents, Magentic-One | Yes | Injected failures only | Faulty agents and error type | Fleiss 0.85 on 100 samples |
| AFTraj-2K (`zhang2026agentforesight`) | [HF](https://huggingface.co/datasets/ZBox008003/AFTraj), CC-BY-4.0 | 2.2 MB, parquet | 2,272 (1,158 safe, 1,114 unsafe) | AutoGen, MetaGPT, Smolagents; no framework field | Yes (role) | Yes | Yes | Not established |
| MAADBench-Full (`ma2026maadbench`) | [HF](https://huggingface.co/datasets/hww123/MAADBench-full), MIT | 5,200 JSON files, about 70 KB in three samples; total not established | 5,200 (1,473 escaped, 3,727 failed) | One custom sequential workflow, 5 LLMs | Yes | Yes | Yes, checked against ground truth | Not applicable (rule-based) |
| TraceElephant (`chen2026traceelephant`) | [GitHub](https://github.com/TraceElephant/TraceElephant), CC-BY-4.0 | 597 MB zip, JSON | 220 released | Captain-Agent, Magentic-One, SWE-Agent | Yes | Failures only | Yes | Alpha 0.72 agent, 0.64 step |
| MP-Bench (`in2026mpbench`) | [GitHub](https://github.com/adobe-research/multi-agent-eval-bench), noncommercial research only | Not established | 289 | 169 hand-crafted, 120 automatic | Not checked | Not checked | Yes, 3 experts | 16.2% unanimous (Fig 3a) |
| Who&When Pro (`liu2026whowhenpro`) | HF `tmpxv7/who-when-pro`, CC-BY-4.0 | 3.5 GB tar | 12,326 | 15 agent systems | Not checked | Injected failures | Yes | Kappa 0.73 (Table 3) |
| Silent failures (`pathak2025silent`) | Not released | n/a | 4,275 and 894 (counts inconsistent) | Two orchestrated applications | Per paper, yes | Anomaly label by rule, not task failure | No | 97.6% and 80.6% as printed |

### 2. Datasets for H5

- **Primary public choice: MAADBench-Full.** It has one system, natural failures, both outcomes and the same rooms repeated. My profile: 1,600 model-by-condition-by-room units run at three temperatures; 337 have mixed outcomes, giving 674 within-task pairs.
  - The number of puzzles predicts failure at 0.75 pooled and 0.50 within task, which shows the difficulty confound directly.
  - Failed rooms stop early, so having fewer steps predicts failure within task at AUROC 0.78. Score fixed early prefixes only.
  - Repeats differ in temperature. The tasks are synthetic and agent order follows a fixed scaffold.
- **Secondary: AFTraj-2K.** Report natural and injected failures separately. My profile: 728 injected and 386 natural. Natural failures share only 7 tasks with safe runs, so no useful within-task test is possible. Shorter length alone separates injected runs at AUROC 0.80 (math), 0.70 (coding) and 0.74 (agentic).
- **Not suitable:** Who&When, AEGIS and TraceElephant (failures only), TRAIL (almost no clean runs), MAST-Data (no outcome field).
- **Best test:** our own testbed, with repeated runs per task under identical settings.

### 3. Datasets for offline routing

None is adequate. Predicting the logged next agent also measures imitation, not routing quality, because no dataset examined gives correct routes. Top-1 accuracy from my profile, 5-fold:

| Set | Traces | Majority class | Order-1 Markov |
|---|---|---|---|
| AFTraj math handoffs | 741 | 0.987 | 1.000 |
| AFTraj coding handoffs | 512 | 1.000 | 1.000 |
| AFTraj agentic handoffs | 585 | 0.379 | 0.742 |
| Who&When hand-crafted, orchestrator choice | 54 | 0.864 | 0.881 |

- AFTraj agentic is the only one of these with room for improvement. WebSurfer accounts for 602 of 689 orchestrator choices in Who&When.
- MAST's Magentic subset (195 traces) and TraceElephant's Magentic-One failures (91) are possible additions that need parsing; I did not profile them.
- AEGIS runs are corrupted, and every MacNet and Debate test trace has the same agent sequence.
- AgentBake (HF `zzh237/agentbake-traces`, mixed research-only licence) records agent activations across many small systems, with few traces each.

### 4. Prior work on learned normality and surprise

| Key | Signal | Trained on | Relation to H5 |
|---|---|---|---|
| `shen2025masc` | Error in predicted next-step embedding, Eqs 7 to 12 | Normal steps | Same idea, at step level |
| `zhu2026fabloc` | Difference between predicted and actual latent, Eqs 5 to 7 | Normal transitions, plus failure labels for the alarm | Same idea, at run and step level |
| `yeh2026oat` | Neural CDE latent error, Eq 10 | Successful runs | Same idea, steps inside failed runs |
| `zhang2026agentsov` | State-prediction error, Eq 9 | See paper | Same family, linear |
| `dubey2026realtime` | Next-step telemetry error with CUSUM | Healthy runs | Same idea, at run level |
| `cho2026automata` | Bigram cross-entropy | Traces | Same idea, symbolic |
| `zhao2026promas` | Predicted transition risk | Labelled failures | Forecasts before the step runs |
| `zhang2026duotrace`, `solomon2025lumimas` | Reconstruction error | Successful or benign runs | Related |

### 5. Known problems

- **Injected errors:** AEGIS, Who&When Pro and most of AFTraj; surface cues reveal many labels (`xu2026auditing`).
- **Label noise:** ambiguous decisive steps (`in2026mpbench`); LLM-judge labels in MAST-Data.
- **Contamination:** the AEGIS card reports that 96 test records matched training records in the August 2026 release, fixed in December 2026. Earlier published AEGIS results may be affected. The `is_injected` flag appears in 156 of 600 test records and must be removed from inputs.
- **Revisions:** MAST's human rounds used different taxonomy versions, and AEGIS changed size. Pin dataset revisions.
- **Licences:** MP-Bench is noncommercial; Who&When has no licence on its data card; TRAIL needs a login.
- **Reused tasks:** the two Who&When subsets share 45 questions (my profile), so splitting by file can leak tasks.

## Threats to our novelty

1. **H5 is not new as an idea.** `shen2025masc` predicts the next step's embedding from multi-agent history and treats the residual as an error signal. Its target concatenates the acting agent's role embedding with the output (Eq 5), so it already predicts, implicitly, who acts next.
2. **A JEPA-type loss has already been used on multi-agent traces.** `zhu2026fabloc` Eq 6 matches a predicted next latent to a stop-gradient latent from a trained projection. It does not use the name JEPA, its text encoder is frozen, and failure labels also shape the latent. We must not claim to be the first to do latent next-state prediction on agent traces.
3. **What still appears open:** predicting a separate next state for each candidate agent, using that to route in place of the supervisor, and testing the prediction objective against controlled alternatives. This rests on my searches only.
4. **Safer framing for H5:** a within-task replication of a contested claim, with trivial baselines, on natural failures.

## Limits of the search

- Four planned arXiv queries never ran, and three forward-citation lookups failed. The late discovery of MASC, ProMAS, AgentSoV and FABLoc suggests other close work may still be missing.
- The arXiv API verified 39 rows. The other 20 were checked against arXiv abstract pages, recorded as `publisher_page`.
- "Read in full" means text retrieved and fields extracted, not a line-by-line reading. 37 rows are abstract-level and carry no result numbers.
- MAST's peer-reviewed venue was not checked. Venues otherwise come mostly from arXiv comments.
- Not opened: TRAIL files (gated), Who&When Pro (3.5 GB), the full MAST file and most TraceElephant content (I read only its file list and two small records).
- Many sources are 2026 preprints without peer review. No published result was reproduced.
