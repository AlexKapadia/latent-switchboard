# Spot check of extracted results

Date: 2026-12-27. Checker: one LLM agent with a fresh context, separate from the eight reviewers.

## How this was done

- Source text: the arXiv PDF of each paper, converted with `pdftotext -layout`; the Zenodo PDF for Agentic-JEPA. Numbers were read from table cells and body text, never from memory.
- Extra sources: the WorkBench licence file and README, the MAADBench dataset card and file listing, the `teinemaa2019outcome` preprocessing scripts, the arXiv abstract page of `laitenberger202635332` and the ICLR 2027 dates page.
- Checked: `headline_result` in every selected row, plus the points named in the task. Other fields (`method`, `relation_to_project`, `notes`) were checked only where a named point depended on them. They were not audited in full.
- Verdicts: `CONFIRMED`, `MINOR`, `WRONG`, `UNSUPPORTED`, `NOT_CHECKED`. An item takes the worst verdict of its parts.
- Sample for Part B: 525 rows, 221 with `read_depth = full`. Rows for Part A papers were removed (including `lu2026plateau`, the same paper as item 15). The rest was sorted by (file, key) and drawn with `random.seed(20261227)` and `random.sample(pool, 20)`.

## Summary

| | Items | CONFIRMED | MINOR | WRONG | UNSUPPORTED | NOT_CHECKED |
|---|---|---|---|---|---|---|
| Part A, by item | 20 | 15 | 3 | 2 | 0 | 0 |
| Part A, by CSV row | 31 | 25 | 4 | 2 | 0 | 0 |
| Part B | 20 | 18 | 2 | 0 | 0 | 0 |

- **No number in any checked `headline_result` was wrong.** Both WRONG verdicts concern a reviewer's description or interpretation (`relation_to_project` in `levy2026tabagent`, `method` in `weytjens2021leakage`).
- Part B material error rate: 0 of 20. The exact two-sided 95% interval is 0% to 17%, so this sample cannot exclude a material error rate of several percent in the remaining rows.
- Part A was chosen by importance, not at random. Its rates do not estimate the rate for the whole set.
- The usual weakness is a dropped qualifier: one seed, one task, one pooling method, or which decision was actually replaced.

## Part A

| # | Key (file) | Claim checked | Verdict | Evidence in the source | Correction or caveat |
|---|---|---|---|---|---|
| 1 | `controlflowtax2026` (t1), `cheng2026controlflowtax` (t2, t8) | Routing is 42.5% of cost, 66.5% of input tokens, 19.4% of time; time cut 33.2%, then 12.9 to 14.4%; what the specialised model is | CONFIRMED (3 rows) | Section 1: "control accounts for 42.5% of baseline reference cost and 66.5% of input tokens. It also occupies 19.4% of baseline elapsed time". Table 4: Jev 49.6 [42.9, 56.3], 33.2 [19.6, 46.7]. Section 5.7: "12.9%, 13.4%, and 14.4%" | The shares are for task D01 only (t1 does not say so). D01 ran serially and D02 to D04 concurrently, so the time cuts are not directly comparable. Jev (`jev-1.13.0`, TypeSafe AI) is a proprietary decision model that returns typed choices with probabilities, non-autoregressively. Section 3.4 says neither an encoder-only backbone nor a parameter count is disclosed. It is not evidence about a small open classifier. |
| 2 | `levy2026tabagent` (t1, t8) | Boosted trees replace LLM decision heads | CONFIRMED | Section 3.3: "TabHead is CatBoost in every" main result | |
| 2 | same | Sub-agent routing tied with best fixed default | CONFIRMED | Table 1: 38 against 36, chance 16, GPT-5.4 23, oracle 58. Table 20: +2.3 pp [-0.5, +5.1] | |
| 2 | same | 2.7 ms decision time | CONFIRMED, with caveat | "2.682 ms ... against 7.50 s and $0.052 for the GPT-5.4 shortlister it replaces" | Measured on tool shortlisting (about 48 candidates), not on routing. `t1_routing.md` line 57 lists it among routing decision times. |
| 2 | `levy2026tabagent` (t1) | `relation_to_project`: "a GBT already replaces LLM routing decisions with a live non-inferiority-style test" | **WRONG** | Section 5: "replacing only CUGA's generative shortlister with TabHead on 24 held-out cross-application tasks ... leaving the rest of the agent ... untouched" | The live test replaced a **tool shortlister**, not a router. Routing was scored offline only. No non-inferiority test or margin is used; the authors call it "a promising in-loop signal rather than a broad claim". The t1 headline should name the shortlister. The t8 row has this right. |
| 3 | `wang2026guijepa` (t3, t5), `wang202636877` (t4) | One latent per candidate; random initialisation matches pretraining; margin fallback | CONFIRMED (3 rows) | Table 8: jointly fine-tuned 82.8 / 56.1, randomly initialised 82.6 / 57.0. Section 5.1: "+0.50 High / -1.01 Low". Table 9: 0.467 against 0.788 for copying. Appendix J: AUROC 0.74 to 0.77; 69.48 High at 50% coverage | 84.1 / 61.0 is seed 3; the three-seed means are 83.09 / 60.12. The +0.50 / -1.01 figures are also seed 3. Table 8 also shows that removing the predictor and retraining with an identity map costs 20.5 / 14.0 points. So the action-conditioned pathway matters; its dynamics pretraining does not. |
| 4 | `rodrigogines2026agenticjepa` (t4, t5) | Next-state embedding per action, closest to goal; 100% and 0%; worse than random overall | MINOR (2 rows) | Eq. 3. Tables 2 and 3: 1.000 and 0.000. Table 5, OOD success: 0.000, 0.143, 0.000, mean 0.048. Section 6.6: -0.309 [-0.341, -0.275] | 100% and 0% are for seed 42. Over three seeds: in distribution 0.700 +/- 0.42, out of distribution 0.048 +/- 0.07 (seed 123 solved one held-out environment). The comparison with random also uses seed 42 only. Random scores 0.892 in distribution, so success there separates methods poorly. |
| 5 | `gupta202629528` (t4), `gupta2026jepaehr` (t6) | Masked modelling beats every JEPA variant on four tasks; SIGReg collapsed | CONFIRMED (2 rows) | Table 1: .774/.695/.878/.720 against Future JEPA .757/.681/.870/.708. "frozen-encoder linear probes with mean pooling". "SIGReg was unstable and collapsed" | The best JEPA is close (0.8 to 1.7 points of AUROC). Only mean pooling was probed. |
| 6 | `wang2025strmac` (t1, t3) | State encoder matched to agent embeddings; fixed agent 56.1 against 55.3 | CONFIRMED (2 rows) | Table 1 (all recorded cells match). Table 5: AgentBHC, Qwen2.5-32B 56.1; Table 1: STRMAC 55.3 | With the other two backbones the router beats that agent (64.0 against 62.4; 53.2 against 51.0). |
| 7 | `li2026progrouter` (t1, t5) | Scalar progress gain; routes LLMs; 97.1 against 93.0 | CONFIRMED (2 rows) | Eq. 3: y = P(s, m). Eq. 15: y = g(s_t+1) - g(s_t). Table 1(a): Qwen 3.5 35B 97.1 at 5,443 J; ProgRouter 93.0 at 4,796 J | HumanEval Plus only. The 35B setting exceeds the paper's 4,800 J budget, so the authors exclude it from their "best" claim. |
| 8 | `shen2025masc` (t7) | Predicts next-step embedding; AUROC 77.84 and 75.62 | CONFIRMED | Table 1, LLaMA-3.1-8B, without ground truth: 77.84/20.79 and 75.62/21.72. Eqs 7 and 9 | Best of two backbones; Qwen-2.5-7B gives 68.52 and 68.60. Step accuracy is only about 21%. With ground truth given, AUROC is lower (69.10, 69.62). |
| 9 | `zhu2026fabloc` (t7) | Predicted latent against stop-gradient latent; MASC 74.36% false alarms | CONFIRMED | Eq. 6: 1 - cos(z-hat_t+1, sg(z_t+1)). Table 1: MASC overall FAR 74.36; FABLoc 74.33 / 4.54 | MASC's rate varies by domain: Math 99.43, Coding 24.07, Agentic 96.49. |
| 10 | `esfandyaridoulabi2026disentangling` (t7) | Difficulty oracle 0.945 pooled, 0.500 within task | CONFIRMED | Table 2: 0.9454 and 0.5000 on corpus C1 | The within-task 0.500 holds by construction: the score is constant within a task. Trajectory predictors reach 0.52 to 0.65 within task in the same table. The text is in Section 5.1 rather than 5.2. |
| 11 | `vanstraten2025siamsa` (t6) | Loses to best baseline on next activity and three outcomes | CONFIRMED | Table 2: 79.48 against 83.47; 85.65 against 88.77. Table 3: 73.58/75.43, 80.04/80.86, 75.39/75.76 | |
| 12 | `teinemaa2019outcome` (t6) | Best XGBoost AUCs; label definition | CONFIRMED | Table 8 column maxima: .70/.62/.70 and .84/.81/.80. Script: last offer event per case, kept if cancelled, accepted, or declined/refused | The paper names the tasks only `_1`, `_2`, `_3`, "based on the final outcome of a case". The mapping to accepted, declined and cancelled agrees with the class ratios in Table 6 and the authors' 2018 paper. The label rule comes from code, as the reviewer noted. Each figure is the best of 11 configurations chosen after the fact. |
| 13 | `weytjens2021leakage` (t6) | Training cases finish before the test period; last 20% form the test set | CONFIRMED | Section 5.5: "only retaining in the training set those cases that are completed before the separation time". Section 5.4: "the last 20% of the datasets' cases chronologically" | Cases that straddle the separation time also enter the test set, with only their later prefixes (Section 5.6). |
| 13 | same | `method`: "debiasing at both ends of the log" | **WRONG** | Section 5.3 debiases the end of the dataset; Section 5.6 the beginning of the **test set**. Section 5.5: "the training set will contain two biased zones ... at its beginning and end. It is left to researchers to debias these zones as they see fit" | Both ends of the *test set* are debiased. The start of the log and the end of the training set are not. `t6_process_mining.md` line 119 repeats the error as a design rule. |
| 13 | same | Durations, dates and case counts | MINOR | Table 4: 32.3 days, 2012-01-05, 47.8 days. Table 3: 7,019/2,468 and 21,404/7,902 | Values right. Durations and dates are in Table 4, not Table 3. |
| 14 | `wang2026misguided` (t2) | -1.0 +/- 1.8 to -10.5 +/- 2.8 | CONFIRMED | Table 1: vLLM SR -1.0 +/- 1.8; Orca -10.5 +/- 2.8 | The random mixture uses models some routers could not access. Table 6 adds an older pair (GPT 5.6 Luna and Sol) for those routers; against that pair the values run from +0.4 +/- 2.4 to -8.0 +/- 2.6. After matching, the caption says five routers are "within noise" and the rest underperform. No router is significantly better in either table. vLLM SR was fitted on the authors' training data. |
| 15 | `lu2026routingplateau` (t2), `lu2026plateau` (t8) | kNN 76.95, best 77.01, 21 routers | CONFIRMED (2 rows) | Table 1: Zooter 77.01, kNN 76.95, spread 0.22. "We evaluate 21 routers in total". B.4.4: "11.4-37.2 pp" | The averages cover 20 routers; OptLLM has no average. |
| 16 | `styles2024workbench` (t2) | 690 tasks, 69 templates, MIT, state-based scoring, no LLM judge | CONFIRMED | Table 3: 69 and 690. Section 3.4: sandbox databases must "match the ground truth outcome". Table 5 cells match. Repository LICENSE: MIT | The 2024 scores use the uncorrected benchmark. |
| 16 | `styles2026workbenchrevisited` (t2) | Corrected re-run, 24 models | MINOR | Table 1: 97.7, 70.7, 48.6, 38.3 (44.3 side effects), 31.3 | Values right. The paper says "Qwen3.5", not "Qwen3.5-flash"; the flash name appears only in the repository's model list. The paper also warns that this scoring "can't grade pure-retrieval question answering that leaves the sandbox unchanged". |
| 17 | `ma2026maadbench` (t7) | 5,200 runs, 1,473 / 3,727, MIT; 0.70 against 0.88 | CONFIRMED | Section 4.2: DOMINANT 0.70, XGBoost 0.88. Table 9: .702, .878, autoencoder .511. My count of file names: 1,473 escaped, 3,727 failed. Dataset card: MIT | The outcome split is in the dataset, not the paper. AUROC is for anomaly detection against step labels, not run success. |
| 18 | `miller2024errorbars` (t8) | Paired differences, clustered errors, unit | CONFIRMED | Section 1, recommendations 2 and 4. Table 4: 1.34 against 0.44. Section 5: 13.2% to 7.5% at n = 198 | The paper's unit is the **question**, with clusters for related questions. "Task as unit" is our adaptation. In WorkBench the matching cluster is the template. |
| 19 | `wu202628350` (t4, abstract depth) | Response to actions never varied in a state is not identified | MINOR | Abstract: "under a local linear approximation we prove the action response is unidentified along any direction the policy never varies within a state" | The row drops two conditions: the local linear model and *no* variation within a state. Rare variation gives little information, not none. Proposition 1 is an identity on the design matrix for continuous actions. Applying it to discrete agent choice is our inference. |
| 20 | `laitenberger202635332` (t4) | Proposition 1; venue "ICLR 2027" | CONFIRMED | Proposition 1: "a suitable b reverses any strict goal-distance comparison among distinct realized states". Table 1 cells match. PDF header and arXiv comment: "Published as a conference paper at ICLR 2027" | **The premise that decisions cannot exist yet is mistaken.** The ICLR 2027 dates page gives "Final Decisions Dec 16 '26"; the paper was posted on 21 December. Acceptance is the authors' statement; OpenReview's API demanded a browser challenge, so I could not confirm it there. The proposition shows the ordering is not *guaranteed*. Empirically goal distance still beat random (Table 3: .52 against .36 at b = 1.5). |

## Part B

| # | Key (file) | Claim checked | Verdict | Evidence in the source | Correction or caveat |
|---|---|---|---|---|---|
| 1 | `lin2025supervisoragent` (t8) | Tokens -29.68%; latency +37.27%; monitor 15.45% | CONFIRMED | Tables 6 and 7: 371.12, 29.68%; 233.96 to 321.15 s | The appendix defines 15.45% relative to the baseline's tokens. |
| 2 | `handoffcurves2026` (t2) | No gain from later handoff at any weight; fixed policy better at 0.2 to 2; +0.055 at 0.05 | MINOR | Section 5.1: no benefit "at the 35B start on BFCL or MultiWOZ at any tested cost weight". Section 5.2: "0.055 [0.015, 0.098]" | Holds for the 35B start. From the 8B start on BFCL, later handoff "adds 4.7 points of success at [weight] 1 at almost no extra cost", which the authors offer as a hypothesis. |
| 3 | `wang2025anymac` (t1) | 90.62, 89.84, 84.58 | CONFIRMED | Table 1, Avg. column | Baseline figures are copied from the G-Designer paper. |
| 4 | `dubey2026realtime` (t7) | 0.885, 0.527, 0.745, 0.048, 0.31 to 0.42 | CONFIRMED | Sections 5 and 5.1; contribution 7 | |
| 5 | `sengupta202615394` (t4) | +2.53, p = 0.003, none survives correction | CONFIRMED | Section I; Table III | Three seeds; the unpaired p-value is 0.16. |
| 6 | `garg2026unsolvability` (t2) | 79.3 majority; 79.27, 79.30, 79.40; controls 79.30 | CONFIRMED | Tables 14 and 15 | |
| 7 | `fu2025c2c` (t3) | 5.36, 4.15, 3.06; 3.46x, 1.51x, 14.41x | CONFIRMED | Section 4.2 | The 14.41x case is a sharer that ignores instructions and writes very long text. |
| 8 | `ye2025kvcomm` (t3) | 7.82x; 2.24x to 6.72x | CONFIRMED | Tables 2 and 3 | |
| 9 | `cui2026rsianything` (t5) | 29.2, 31.2, 26.3, 26.0; +2.83 [0.17, 5.50] | CONFIRMED | Section 3.1; Table 2 | |
| 10 | `ramesh2025activations` (t3) | 85/83, 47/37, 64.0/75.0 | CONFIRMED | Table 3 | |
| 11 | `bala2026setvalued` (t2) | F1 and latency values | CONFIRMED | Tables 1 and 3 | |
| 12 | `hofman2023prereg` (t8) | All but one saw value; half would respect the plan | CONFIRMED | Section 5.2.5: "half of the participants made clear they would respect the pre-registered plan" | |
| 13 | `jin2026primitives` (t3) | Random selection loses 4.9 to 12.4; token averages | CONFIRMED | Table 5; Table 13 (Qwen3-4B): 5,238, 14,343, 3,280, 3,350 | |
| 14 | `delarubia2026identical` (t8) | 0.0107 against 0.0095; 28 to 44% | CONFIRMED | Section 1; Table 3 | |
| 15 | `boukhari202605173` (t4) | SST-2 0.617/0.618; MRPC 0.583/0.635; rank 242/249 | MINOR | Tables 7 and 8, mean pooling | Mean pooling only. The hybrid wins on SST-2 with attention pooling (.643/.635) and on both sets with max pooling (.600/.595, .618/.576). Rank 242/249 is SST-2; for MRPC it is 184/186. |
| 16 | `zhou202404983` (t4) | TD-MPC2 all 0.00; DreamerV3 1.00, 1.00, 0.64, 0.30 | CONFIRMED | Table 1 | |
| 17 | `ghasemabadi2026mhlc` (t3) | 0.56 against 0.59; cost -85.8% | CONFIRMED | Table 1 | The small model alone scores 0.51 and is counted as free. |
| 18 | `zhang2026agentforesight` (t7) | 66.44 against 46.56 | CONFIRMED | Table 1 (DeepSeek-V4-Pro) | `zhu2026fabloc` reports 56.58 for the same baseline on the same dataset, so that gap depends on the set-up. |
| 19 | `teinemaa2018stability` (t6) | RF and XGBoost AUCs; LSTM quote | CONFIRMED | Table 3, columns RF and XGB; "LSTM often does not achieve the highest AUC" | These are the single-run columns. The five-run columns are higher for BPI 2017 (up to .843, .813 and .820). |
| 20 | `terver202524497` (t4) | 78.8/64.1; 70.2/66.0; planner; model size | CONFIRMED | Table 2; Section 6 | |

## Suggested corrections

The topic files were not edited.

1. `t1_routing.csv`, `levy2026tabagent`: state in `headline_result` and `relation_to_project` that the live test and the 2.682 ms figure concern a tool shortlister, and that routing was evaluated offline. Adjust `t1_routing.md` line 57, which lists 2.7 ms as a routing decision time.
2. `t6_process_mining.csv`, `weytjens2021leakage`: change to "debiasing at the end of the dataset and the beginning of the test set; training-set ends left to the researcher"; cite Tables 3 and 4. Adjust `t6_process_mining.md` line 119, and decide explicitly whether to trim the training set.
3. `rodrigogines2026agenticjepa` (t4, t5): add the three-seed means, including 0.048 out of distribution.
4. `wu202628350` (t4): add the local linear condition, and mark the step to discrete agent routing as our inference.
5. `styles2026workbenchrevisited` (t2): use the paper's model name, "Qwen3.5".
6. `handoffcurves2026` (t2) and `boukhari202605173` (t4): add the 35B-start and mean-pooling qualifiers.

## Judgement

Numbers and table references can be relied on: every recorded headline number that was checked appears in the source. Sentences that interpret a paper for our project are less reliable, and should be checked against the paper before a design decision rests on them. Two of the 20 key items had such an error. The `weytjens2021leakage` error was repeated in a topic summary as a design rule, and the shortlister timing of `levy2026tabagent` appears in another as a routing time. Statements about code or data the reviewers inspected themselves were checked here only for the WorkBench licence, the MAADBench counts and licence, and the 2012 and 2017 label rules.
