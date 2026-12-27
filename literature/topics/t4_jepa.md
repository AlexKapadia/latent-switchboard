# t4_jepa: JEPA and latent world models

Reviewed 2026-12-27. Data: `literature/topics/t4_jepa.csv` (61 rows: 60 relevant or background, 1 excluded). 34 rows are `full`. Of these, 15 had the main body read; 19 are marked "Partial" in `notes`, which means the full text was opened and the fields were taken from it, but only the named sections were read.

## 1. Search strings and sources actually used

| Source | Query | Outcome |
|---|---|---|
| arXiv API | id lookup of 2603.19312 and 2509.14252 | worked |
| arXiv API | JEPA, 60 most recent | worked (all December 2026) |
| arXiv API | JEPA with time series / tabular / event terms; with planning / action; with collapse / baseline; title queries; batch lookup of the other identifiers | **failed, HTTP 429 every time** |
| arXiv abstract pages | every arXiv row in the CSV | worked; source of title, authors, date |
| arXiv HTML | 40 papers | worked; PDF used for 2603.14131 and Agentic-JEPA |
| Web search | JEPA with event log, agent traces, LLM agent routing | no routing work found |
| Web search | JEPA with business process event log; JEPA with predictive process monitoring, BPI 2012, BPI 2017 | no BPM work; led to DES-JEPA |
| Web search | JEPA with transactions, clickstream | sequence models only |
| Web search | JEPA latent world model with tool selection or agent routing, next state per candidate action | none found |
| Web search | learned world model to route between LLM agents, replacing the orchestrator | learned routers, none with a latent dynamics model |
| Web search | "Agentic-JEPA", "DES-JEPA", LeCun position paper by title | found the first two; see section 3 for the third |
| Semantic Scholar | forward citations, see section 2 | worked after retries |
| GitHub | repository pages and API | licence and last commit where shown; no code was run |

## 2. Snowballing

- **Forward** (Semantic Scholar citations): LeWorldModel (first 300 returned, so possibly truncated), LLM-JEPA (63), TS-JEPA (22), HEPA (6), GAIT (1), LR-JEPA (0). Titles were filtered by keyword for LeWorldModel and TS-JEPA; for the others the whole title list was read. This found GUI-JEPA, the EHR evaluation, the fallback-predictor study, the impossibility result, Fork-JEPA and the forecasting evaluation.
- **Backward**: informal, from the reference lists of LeWorldModel, LR-JEPA, UX-JEPA, HEPA and GUI-JEPA. GUI-JEPA led to **Agentic-JEPA**, which is not on arXiv and which no keyword search had found.
- Not snowballed: Agentic-JEPA, DES-JEPA, GUI-JEPA forwards.

## 3. Seed verification

| Identifier | Title in brief | Title found | Status |
|---|---|---|---|
| arXiv:2603.19312 | LeWorldModel | LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels (Maes + 4) | OK, arXiv API |
| arXiv:2509.14252 | LLM-JEPA | LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures (Huang + 2) | OK, arXiv API |
| none given | I-JEPA | 2301.08243, Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture | OK, abstract page |
| none given | V-JEPA | 2404.08471, Revisiting Feature Prediction for Learning Visual Representations from Video | OK, abstract page |
| none given | V-JEPA 2 | 2506.09985, V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning | OK, abstract page |
| none given | VICReg | 2105.04906, VICReg: Variance-Invariance-Covariance Regularization | OK, abstract page |
| none given | LeJEPA and SIGReg | 2511.08544, LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics | OK, abstract page |
| none given | BYOL | 2006.07733, Bootstrap your own latent | OK, abstract page |
| none given | data2vec | 2202.03555, data2vec: A General Framework | OK, abstract page |
| none given | DINO-WM | 2411.04983, DINO-WM | OK, abstract page |
| none given | TD-MPC2 | 2310.16828, TD-MPC2 | OK, abstract page |
| none given | Dreamer | 2301.04104, Mastering Diverse Domains through World Models | OK, abstract page; DreamerV3 assumed |
| OpenReview | A Path Towards Autonomous Machine Intelligence | exists according to web search and citing papers | **UNVERIFIED**: OpenReview asked for a browser challenge |

No seed was mismatched or missing.

## 4. Synthesis

**The core idea is no longer new.** `rodrigogines2026agenticjepa` predicts the next-state embedding for every valid action and takes the action closest to the goal embedding, on text states that imitate workflows. `wang202636877` replaces a decoding agent with one latent per candidate and an argmax. `laitenberger202635332`, accepted at ICLR 2027, picks textual actions from a finite set with a from-scratch JEPA. What no paper found here does is let the candidates be *agents*, learn from *real process logs*, or compare against an *LLM supervisor's routing step*.

**Settled.**
- A JEPA can be trained at laptop scale without collapsing (`maes202619312`, `petersen202611130`, `comi202614080`).
- Goal distance is the default decision rule and can be wrong even with a perfect predictor: `laitenberger202635332`, Proposition 1. Rules trained on value or preference do better (`destrade202500844`, `duong202621055`).
- Squared-error latent prediction returns the conditional mean, which is a poor target when several next states are plausible (`dinh202623531`; conceded in `terver202524497`). Process logs branch, so this applies to us.

**Contested.**
- *Is latent prediction better than masked reconstruction on discrete data?* The most relevant controlled comparison says no: `gupta202629528` finds masked modelling ahead on all four clinical tasks although the JEPAs did not collapse. `dinh202623531` reports chance-level text representations. `boukhari202605173` finds parity. On time series the result is mixed (`ennadir202525449`, `petersen202611130`), and `feng202631680` finds that the sign depends on the backbone. `skenderi202316014` and `thimonier202405016` report gains, the first with copied baselines and the second with boosting still ahead on some sets.
- *Does dynamics pretraining help the decision?* `wang202636877`: a random predictor does as well. `petersen202611130`: differences of at most 0.003. `reddy202616795`: a shuffled target beats the aligned one. These three results are the strongest warning for this project, because they attack the step we would claim matters.
- *Is SIGReg a sufficient guard?* `balestriero202508544` proves properties of the marginal. `chen202626987` constructs a case in which all optima discard the needed variable. `gupta202629528` saw SIGReg collapse in preliminary runs, and `sun202621596` reports encoder collapse behind a healthy projector.

**Causal problem.** A log holds one action per state. `wu202628350` shows that the response to actions never varied in a state is not identified, and that more logs do not repair this. `li202628528` makes the same point for expert data. Predicting "what if another agent had acted" from BPI logs is therefore extrapolation unless similar states were handled by different resources. Their remedy, replaying the state, is not available for logs.

**Simple baselines are strong.** In `comi202614080`, per-task frequency and next-call models beat the JEPA in distribution. In `zi202635256`, JEPA is best in no domain and frequency-based tool choice gives higher system accuracy than LLM choice. In `rodrigogines2026agenticjepa`, random choice beats the JEPA over all environments. `ren202622322` reports that imitation can beat planning.

**Transfer.** `rodrigogines2026agenticjepa` falls from 100% to 0% on unseen environments. `math202638445` avoids the vocabulary problem with a learned codebook, and still trails fully trained models on the smaller vocabularies.

**Missing from the literature found.** (a) JEPA on BPM logs. (b) JEPA routing between agents. (c) A JEPA router against majority-class, Markov, gradient-boosting and masked-modelling baselines on the same split. (d) Effective rank reported together with decision quality on discrete data. `yang202610840` reports rank with rollout stability, but on clinical records with an 8B encoder.

**What this implies for the design** (reviewer's judgement).
1. Claim an empirical test, not a new method. A careful negative result would add to a consistent pattern.
2. Required arms: majority class, first-order Markov, gradient boosting on case features, supervised next-activity model with the same encoder, masked modelling with the same encoder, JEPA with random-initialised predictor, shuffled-target JEPA, regulariser-only.
3. Compare goal distance with a learned cost head, and a point prediction with a mixture or codebook.
4. Before any routing experiment, check that the prediction changes with the candidate agent, and compare it with copying the current state.
5. Keep constant case attributes away from the JEPA loss, or test with and without: `sobal202210831` shows that slow features can satisfy the loss alone.
6. Report effective rank on encoder and projector output, and at least five seeds; one seed in three failed in `rodrigogines2026agenticjepa`.

## 5. Answers to the six questions

### Q1. JEPA on non-vision sequential or discrete data

| Key | Data | Against masked, contrastive or supervised | Location |
|---|---|---|---|
| `gupta202629528` | clinical event sequences | loses to masked modelling on 4 of 4 tasks, same backbone | Table 1 |
| `math202638445` | 8 event data sets incl. HDFS and BGL logs | below the best fully trained model on 4 of 4 small-vocabulary sets; no masked, Markov or majority baseline | Table 1 |
| `comi202614080` | simulated agent tool calls | loses to frequency, next-call and supervised in distribution; ahead on new task types | Table 1 |
| `dinh202623531` | text | chance level, far below BERT | Table 2 |
| `boukhari202605173` | text | joint objective about equal to MLM | Tables 7, 8 |
| `huang202514252` | text and code pairs | helps as an auxiliary; 0.00% alone | Tables 3, 10 |
| `sengupta202615394` | same regex tasks | no gain survives correction | Section I |
| `ennadir202525449` | time series | wins 2 and loses 3 of 5 against MAE (my count) | Table 1 |
| `petersen202611130` | time series events | best on 10 of 14 with full labels, 6 of 14 with 10% | main results |
| `feng202631680` | forecasting, 9 backbones | sign depends on backbone | Tables 1, 2 |
| `thimonier202405016` | tabular | best average rank; boosting ahead on some sets | Tables 1, 2 |
| `yang202610840` | clinical records as text | stable rollouts; downstream table not read | Table 2 |

**Verdict:** under matched controls there is no consistent advantage, and the closest data type shows a consistent loss.

### Q2. Collapse and regularisers: formulae

Copied from the full texts. Lines marked *derived* are mine and are not in the papers.

**EMA and stop-gradient** (`grill202007733`)
- Eq. 1: ξ ← τξ + (1 − τ)θ
- Eq. 2: L = ‖q̄_θ(z_θ) − z̄'_ξ‖² = 2 − 2·⟨q_θ(z_θ), z'_ξ⟩ / (‖q_θ(z_θ)‖·‖z'_ξ‖), where bars denote L2 normalisation; the loss is symmetrised over the two views
- Eq. 3: θ ← optimizer(θ, ∇_θ L^BYOL, η); no gradient flows to ξ
- Eq. 4: optimal predictor q* = E[z'_ξ | z_θ]
- Schedule (unnumbered, implementation details): τ = 1 − (1 − τ_base)·(cos(πk/K) + 1)/2, τ_base = 0.996
- There is no guarantee: collapsed equilibria exist and are only conjectured to be unstable.
- V-JEPA Eq. 1 (`bardes2024vjepa`): min_{θ,φ} ‖P_φ(E_θ(x), Δ_y) − sg(Ē_θ(y))‖₁

**VICReg** (`bardes2021vicreg`), batch of n vectors of dimension d
- Eq. 1: v(Z) = (1/d) Σ_{j=1..d} max(0, γ − S(z^j, ε))
- Eq. 2: S(x, ε) = √(Var(x) + ε)
- Eq. 3: C(Z) = (1/(n − 1)) Σ_i (z_i − z̄)(z_i − z̄)^T, with z̄ = (1/n) Σ_i z_i
- Eq. 4: c(Z) = (1/d) Σ_{i≠j} [C(Z)]²_{i,j}
- Eq. 5: s(Z, Z') = (1/n) Σ_i ‖z_i − z'_i‖²₂
- Eq. 6: ℓ(Z, Z') = λ s(Z, Z') + μ[v(Z) + v(Z')] + ν[c(Z) + c(Z')]; Eq. 7 sums over the data
- γ = 1, ε = 0.0001, λ = μ = 25, ν = 1
- *Derived:* at full collapse Var = 0, so v = 1 − √0.0001 = 0.99 and c = 0.

**SIGReg** (`balestriero202508544`)
- Definition 2, Eq. 5: SIGReg_T(A, {f_θ(x_n)}) = (1/|A|) Σ_{a∈A} T({a^T f_θ(x_n)}), with unit directions a. Eq. 4 is the variant with a maximum over directions.
- Epps-Pulley statistic (labelled by name, not number): EP = N ∫ |φ̂_X(t) − φ(t)|² w(t) dt, φ̂_X(t) = (1/n) Σ_j e^{itX_j}, w(t) = e^{−t²/σ²}
- Eq. 9: L_LeJEPA = (λ/V) Σ_v SIGReg + ((1 − λ)/B) Σ_n L_pred
- Reference code: 17 points on [−5, 5], trapezoid rule, target and weight both e^{−t²/2}, result multiplied by N.
- *Derived:* if every embedding is 0, the integral on the infinite domain with the code's weight is √(2π)·(1 − √2 + 1/√3) ≈ 0.409, so EP ≈ 0.409 N.
- `chen202626987` Eq. 4 gives the exact expected value per finite batch: R_N = Σ_j w_j [N|φ_j − p_j|² + 1 − |φ_j|²].

**LeWorldModel** (`maes202619312`)
- Eq. 1: L_pred = ‖ẑ_{t+1} − z_{t+1}‖²₂, ẑ_{t+1} = pred(z_t, a_t); Eq. 2: SIGReg(Z) = (1/M) Σ_m T(h^(m)); Eq. 3: L = L_pred + λ SIGReg(Z); Eq. 6: h^(m) = Z u^(m), u^(m) on the unit sphere
- Epps-Pulley: T^(m) = ∫ w(t) |φ_N(t; h^(m)) − φ_0(t)|² dt, nodes in [0.2, 4], w e.g. e^{−t²/(2λ²)}

**Discrepancies to settle before implementing or verifying**
1. LeJEPA's text weight e^{−t²/σ²} with σ = 1 is not its code weight e^{−t²/2}.
2. LeJEPA multiplies by N; the formula printed in LeWorldModel does not. The integration range differs too. Regulariser weights are therefore **not transferable** between the two.
3. LeWorldModel Appendix C.2 restates the VICReg covariance without the square and puts ε outside the square root. Use the VICReg paper.
4. The proofs concern the marginal distribution of embeddings. They do not show that task information is kept, and `chen202626987` (Lean 4, unreviewed, not checked by me) gives counterexamples. State verified properties accordingly.

### Q3. Sceptical evidence

In order of weight for us: `gupta202629528` (loses to masked modelling), `wang202636877` (dynamics pretraining unnecessary; worse than copying the state), `reddy202616795` (shuffled target does better), `rodrigogines2026agenticjepa` (0% transfer, worse than random overall), `dinh202623531` (text, chance level), `zi202635256` (best in no domain), `sengupta202615394` (no corrected gain), `feng202631680` (backbone dependent), `wu202628350` (actions not identified from logs), `sobal202210831` (slow features), `chen202626987` (optima that lose the task), `potapov202614131` (fair autoencoder matches on a toy system). Most are 2026 preprints without peer review, several by a single author.

### Q4. Decision rule from predicted embedding to action

| Rule | Papers | Needs |
|---|---|---|
| Distance or cosine to a goal embedding, argmin over candidates | `rodrigogines2026agenticjepa` Eq. 3; `maes202619312` Eq. 4-5; `assran2025vjepa2` Eq. 5; `zhou202404983` Section 3.2; `laitenberger202635332` Eq. 5 | a goal state |
| Goal distance plus ensemble variance penalty | `sobal202514819` Eq. 5-7 | an ensemble |
| Learned value | `destrade202500844` Eq. 1; `laitenberger202635332` Eq. 6; `hansen202316828` Eq. 6 | rewards or step costs |
| Ranking or preference loss | `laitenberger202635332` Eq. 7; `duong202621055` Eq. 4 | ordered pairs |
| Classification over candidate latents | `wang202636877` Eq. 2, cross-entropy | recorded actions |

For routing the action set is small, so candidates can be enumerated and no CEM or MPPI is needed. "Goal" is ill-defined in a loan process, because several end states are valid, which favours a learned cost such as remaining time. The classification rule is imitation, and then the JEPA part must be shown to add something. Planning deeper hurt in `rodrigogines2026agenticjepa` (100% to 40% at three steps).

### Q5. Embedding dimension and effective rank

| Key | Dimension | Effective rank |
|---|---|---|
| `maes202619312` | 192; performance saturates above about 184 (Figure 15) | not reported in the parts read |
| `petersen202611130` | 256 | not extracted |
| `ennadir202525449` | 128 | not extracted |
| `feng202631680` | 64 | not reported |
| `reddy202616795` | 64 | RankMe 58.66 with VICReg weight 0.5; 57.74 with 0.1; 24.61 without |
| `waltz202628897` | 1536 | RankMe 1237.8; participation ratio 59.7 (Table 6) |
| `yang202610840` | 4096 | RankMe 1,740; 662 without warm-up (Table 2) |
| `boukhari202605173` | not extracted | 242 (joint), 249 (MLM) (Table 7) |
| `dinh202623531` | 1024 | about 4.66, then 1.57 (Section 5.3) |
| `gupta202629528` | 768 | stable, plotted only (Figure 3) |
| `rodrigogines2026agenticjepa` | 768 | not reported |

RankMe and participation ratio differ by a factor of about 20 on the same model in `waltz202628897`. Name the measure and give its formula.

### Q6. Default hyperparameters

| Key | EMA | Predictor | Regulariser and weight |
|---|---|---|---|
| `grill202007733` | 0.996 to 1 | MLP | none |
| `assran2023ijepa` | 0.996 to 1.0 | width 384, depth 6 / 12 / 16 | none |
| `bardes2024vjepa` | 0.998 to 1.0 | width 384, 12 blocks | none |
| `assran2025vjepa2` | 0.99925 fixed | action version: 24 layers, 16 heads, width 1024 | none |
| `bardes2021vicreg` | none | none (expander 3 x 8192) | 25 / 25 / 1 |
| `balestriero202508544` | none | not extracted | SIGReg 0.05, batch at least 128 |
| `maes202619312` | none | 6 layers, 16 heads, dropout 0.1, about 10M | SIGReg 0.1; above 80% success for 0.01-0.2 (Figure 16); 1024 projections |
| `petersen202611130` | none | MLP | SIGReg 0.1 |
| `laitenberger202635332` | none | not extracted | SIGReg 1, 256 projections |
| `feng202631680` | none | backbone's own | SIGReg 0.1, 64 slices |
| `gupta202629528` | 0.996 | 2 layers, width 768 | none |
| `rodrigogines2026agenticjepa` | 0.996 to 1.0 | 2 layers, 8 heads, width 512 | none |

LeWorldModel needs BatchNorm, not LayerNorm, before the regulariser, and its performance falls sharply at a weight of 0.5.

## 6. Threats to our novelty

| Claim we might make | Status |
|---|---|
| Predict next-state embedding per candidate and choose from it, on workflow-like text | **Taken**: `rodrigogines2026agenticjepa`; closely related `laitenberger202635332`, `wang202636877` |
| Replace a generative model's decision step with a small latent scorer, with latency gain | **Taken** for mobile interfaces: `wang202636877` |
| JEPA on agent tool-call traces | **Taken** for monitoring: `comi202614080` |
| JEPA on discrete event sequences or operational logs | **Taken** for next-event prediction: `math202638445`; clinical: `gupta202629528`, `yang202610840` |
| Multi-agent JEPA | **Taken** for game control: `kaplowitz202633563` |
| JEPA on BPI 2012 / 2017 | not found |
| JEPA for routing between agents, against an LLM supervisor | not found |
| Matched-control test of whether the JEPA objective adds anything to routing from process logs | not found |

The defensible contribution is the last row. The gap is narrow, and the field moves by the week: most of the threats above appeared between October and December 2026. Repeat the search before submission.

## 7. Limits of this search

- The arXiv API refused all topic queries except the 60 most recent papers. Coverage from January to November 2026 depends on web search and citations, so more competitors may exist.
- "Not found" means not found by these searches. DBLP, ACL Anthology and OpenReview were not searched.
- 19 of 34 `full` rows are partial readings. I did not check proofs, run code or look at figures; values shown only in figures were not extracted.
- Venue is `arXiv` where the arXiv page names no venue. Some of these papers (for example BYOL, DINO-WM, LLM-JEPA) may have been published; the manager should confirm on DBLP.
- Most metadata was read from arXiv abstract pages, recorded as `publisher_page`, because the API was refused.
- GUI-JEPA cites two further systems, LGWM and RSI-Anything, which apply JEPA or world models to interface agents. I did not open them.
- Titles found but not opened that look relevant: SMB-Structure (2601.22128, JEPA on clinical records), PiJEPA (2603.25981), Agentic World Modeling (2610.40927), From Traces to Agentic Worlds (2610.06100).
- One extraction error was found and corrected: hidden padding digits in the PLDM table. All other arXiv `full` sources were scanned for the same problem.
