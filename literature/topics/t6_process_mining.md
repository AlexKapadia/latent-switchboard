# T6: Predictive process monitoring and self-supervised learning on event sequences

Companion table: `literature/topics/t6_process_mining.csv` (49 rows: 47 papers and 2 datasets; 24 papers read in full, 1 excluded). Names in backticks are CSV keys. Searches ran on 2026-12-27.

## 1. Search strings and sources

**arXiv API.** Nine strings were planned. Four returned results; the other five, plus one added JEPA string, returned HTTP 429 on every attempt.

Returned results:

- `all:"predictive process monitoring" AND (all:"self-supervised" OR all:"pre-training" OR all:pretraining OR all:contrastive OR all:masked OR all:"pre-trained")`
- `all:"predictive process monitoring" AND all:transformer`
- `all:"predictive process monitoring" AND (all:leakage OR all:benchmark OR all:bias OR all:drift OR all:reproducibility)`
- `all:"event log" AND (all:"foundation model" OR all:"representation learning")`

Failed (429):

- `all:"event sequences" AND (all:"self-supervised" OR all:contrastive)`
- `all:"next activity prediction"`
- `all:"outcome prediction" AND all:BPIC`
- `all:"predictive process monitoring" AND all:transfer`
- `all:"temporal point process" AND (all:pretraining OR all:"pre-training" OR all:"foundation model")`
- `(all:JEPA OR all:"joint-embedding predictive") AND (all:"event log" OR all:"event sequences" OR all:"business process")`

**OpenAlex.** 17 strings. Themes: predictive process monitoring with self-supervised pretraining, contrastive learning, leakage, foundation model, outcome benchmark and transfer learning; JEPA on event sequences; self-supervision on event and transaction sequences; gradient boosting against deep learning; transfer on BPIC; BERT and masked activity; act2vec; XGBoost and LSTM; label scarcity; case overlap; few-shot language models; one title lookup.

**Web search.** 12 queries. Themes: JEPA with event logs, process mining, event sequences, transactions, user behaviour or health records; BYOL and non-contrastive learning on event sequences; world models on event logs; pretraining on event logs with few labels or linear probes; BPIC 2012 to 2017 transfer; XGBoost against LSTM for outcome AUC; lookups of known papers. Search summaries were used only to find papers, never for numbers.

**Other sources.** Semantic Scholar (snowballing), Crossref and DataCite (metadata), arXiv full text, MDPI, Figshare API (file sizes), GitHub. DBLP was not used.

## 2. Snowballing

Citations and references came from the Semantic Scholar API. Titles were scanned for self-supervision, transfer, outcome, leakage or JEPA, and matches were opened.

| Seed | Forward (citing) | Backward (references) |
|---|---|---|
| `vanstraten2025siamsa` | 2 | 21 |
| `bukhsh2021processtransformer` | 113 | 38 |
| `hu2025processgfm` | 5 | 35 |
| `stritzel2025spice` | 0 | 37 |
| `math2026desjepa` (not a seed) | 0 | 51 |
| `weytjens2021leakage` (not a seed) | 37 | 8 |

## 3. Seed verification

| Identifier | Title in brief | Title found | Status |
|---|---|---|---|
| arXiv:2507.18293 | SiamSA-PPM | Leveraging Data Augmentation and Siamese Learning for Predictive Process Monitoring | OK |
| arXiv:2104.00721 | ProcessTransformer | ProcessTransformer: Predictive Business Process Monitoring with Transformer Network | OK |
| arXiv:2512.16715 | SPICE | Towards Reproducibility in Predictive Process Mining: SPICE -- A Deep Learning Library | OK |
| doi:10.3390/math13243991 | ProcessGFM | ProcessGFM: A Domain-Specific Graph Pretraining Prototype for Predictive Process Monitoring | OK |
| doi:10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f | BPI Challenge 2012 | BPI Challenge 2012 | OK, resolves |
| doi:10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b | BPI Challenge 2017 | BPI Challenge 2017 | OK, resolves |

No seed was missing or pointed to a different paper.

Dataset files (Figshare API; logs not downloaded). Both use the "4TU General Terms of Use" (https://doi.org/10.4121/resource:terms_of_use). We did not review those terms for redistribution.

| Dataset | Log file | Size (bytes) | DATA.xml (bytes) |
|---|---|---|---|
| BPI 2012 | BPI_Challenge_2012.xes.gz | 3,342,406 | 6,394 |
| BPI 2017 | BPI Challenge 2017.xes.gz | 29,658,747 | 7,581 |

## 4. Synthesis

### Settled

**The outcome benchmark is defined.** `teinemaa2019outcome` fixes the labels, the 80/20 temporal split and the AUC protocol for BPI 2012 and 2017. `teinemaa2018stability` gives similar values. BPI 2012 is hard (best XGBoost AUC .62 to .70) and BPI 2017 easier (.80 to .84).

**Evaluation faults inflate results.** `weytjens2021leakage` describes leakage between overlapping cases and bias at the ends of a log. `stritzel2025spice` re-ran published models and got worse results: ProcessTransformer's BPI 2012 remaining-time error rose from 4.6 to 7.8 days. New results need the strict split and simple baselines.

**Large language models add little here.** In `oyamada2025llm` a small recurrent model has the best next-activity accuracy on BPI 2012 and 2017. `fertig2026revisiting` finds sequence models best on all five logs. `weytjens2026goliath` finds no consistent benefit from language pretraining. It also finds that BPI 2012 and 2017 are the only two of its seven logs where language models beat a count of last-activity transitions.

**Self-supervision is established on neighbouring data.** Contrastive learning on transactions (`babaev2022coles`) and BYOL on health records (`li2021hibehrt`) both help, but margins over hand-designed features can be small or negative.

### Contested

**Classical or deep models for outcome.** `teinemaa2019outcome` has XGBoost best most often, and `stevens2022guidelines` puts classical models ahead (average AUC 86.08 against 81.23). `kratsch2020comparison` reports that deep learning generally wins, but its abstract mentions no gradient boosting. We could not read its full text.

**Whether latent prediction beats reconstruction on categorical events.** This is the main question for our project, and the closest controlled test is negative. `gupta2026jepaehr` trains one encoder on hospital records with either masked modelling or JEPA and compares frozen linear probes. Masked modelling wins all four tasks. Predicting the future is the best JEPA variant but still loses. SIGReg collapsed in their preliminary runs.

Other evidence is more favourable but less direct. `petersen2026hepa` wins 10 of 14 benchmarks, on numeric series. `yang2026clinjepa` improves outcome prediction, with an 8B language model encoder. `adam2026smbstructure` gets small gains when JEPA is added to next-token training. `moskvoretskii2024mlem` finds that neither contrastive nor generative pretraining wins everywhere.

**Whether self-supervised pretraining helps on BPI logs.** `vanstraten2025siamsa` and `vanstraten2026siamsaext` apply BYOL to these logs. They lose to supervised baselines on next activity for BPI 2012 and 2017, and on all three BPI 2012 outcomes. The authors claim gains on small logs. In their ablation the average gain over supervised training is 1.3 points, most of it from one log (BAC).

**Transfer between logs.** `weinzierl2025transfer` shows outcome transfer between IT service logs. `hu2025processgfm` reports next-activity transfer between BPI 2012 and 2017, but its design has serious faults (section 5, question 4). `spaeh2026fep` pretrains on 696 logs and does not beat a transformer trained on each log.

### Missing

We found no paper that:

1. trains a model to predict a future latent state on business event logs;
2. evaluates a frozen encoder with a linear probe as its stated protocol on BPI logs;
3. reports outcome AUC on BPI 2012 or 2017 for a self-supervised model under a strict temporal split;
4. measures outcome transfer from BPI 2012 to BPI 2017;
5. compares latent prediction with masked and next-event prediction using the same encoder on event logs.

These are gaps in what we found, not proof of absence. Several transfer and contrastive papers could be screened only by title or abstract (section 7).

### What this means for the experiment

The gap is real but narrow, and existing evidence leans against a large gain. A useful study would keep the encoder fixed and change only the objective: future latent prediction, BYOL, masked modelling and next-event prediction. It should report outcome AUC with a frozen probe at several label fractions. XGBoost on aggregated prefix features, logistic regression and a last-activity count are required baselines. Prefixes must stop before the event that defines the label.

If JEPA only matches masked modelling, that agrees with `gupta2026jepaehr` and is worth reporting. A good result on BPI logs would show that the representation is useful for loan cases. It would not show that the model can route agents.

## 5. Answers to the topic questions

**1. Outcome labels and best AUC.** The label is the last offer event in the case (`teinemaa2019outcome`, preprocessing scripts; class names confirmed in `teinemaa2018stability`). Each class is a separate one-against-rest task. Cases that do not end in one of the three states are dropped.

| Log | Cases | Accepted | Declined / refused | Cancelled |
|---|---|---|---|---|
| BPI 2012, positive share (Table 6) | 4,685 | .48 | .17 | .35 |
| BPI 2012, best XGBoost AUC (Table 8) | | .70 | .62 | .70 |
| BPI 2017, positive share (Table 6) | 31,413 | .41 | .12 | .47 |
| BPI 2017, best XGBoost AUC (Table 8) | | .84 | .81 | .80 |

These are the best XGBoost values over bucketing and encoding choices, not necessarily the best of any classifier. AUC is averaged over prefix lengths, weighted by the number of prefixes. `teinemaa2018stability` (Table 3) gives RF/XGBoost of .690/.680, .610/.605 and .700/.697 for 2012, and .834/.834, .805/.802 and .803/.810 for 2017. SiamSA-PPM uses different BPI 2012 labels, the application events (A_APPROVED and so on), so its results are not comparable.

**2. Split and leakage.** Use the strict temporal split of `weytjens2021leakage` (sections 5.3 to 5.7, Table 3): training cases must finish before the test period starts; the last 20% of cases form the test set; both ends of the log are corrected for bias; very long cases are removed. `teinemaa2019outcome` (section 5.2) uses a milder version that cuts overlapping training events. Rules to add for outcome work:

- fit vocabularies, scalers and pretraining on training cases only;
- keep all prefixes of a case on one side;
- cut each prefix before the label event;
- report results by prefix length.

The strict split was demonstrated on remaining time, so its effect on outcome AUC is unknown. The published AUCs above do not use it, so the baselines must be re-run.

**3. Self-supervised, contrastive or latent-prediction work.**

- On event logs: BYOL (`vanstraten2025siamsa`, `vanstraten2026siamsaext`); masked pretraining (`hu2025processgfm`); next-event pretraining (`pfeiffer2021mppn`); contrastive (`fang2025bpmglam`, `long2026aligning`, `vanstraten2026dtaia`; not read in full).
- JEPA on other event data: `math2026desjepa`, `gupta2026jepaehr`, `yang2026clinjepa`, `adam2026smbstructure`, `petersen2026hepa`.
- JEPA on business event logs: none found.
- Frozen linear probe on event logs: none reported. SiamSA-PPM's released code freezes the encoder although the paper says it is fine-tuned.

**4. Cross-log transfer, 2012 to 2017.** Only `hu2025processgfm` reports it, for next activity: 78.9% from 2012 to 2017 and 82.1% in reverse (Table 9). Treat this as weak evidence:

- the caption describes training on three logs while the rows show one source;
- no temporal order is stated for the split;
- the in-domain model was pretrained on full traces of all logs, including test cases;
- its "risk" task is not the loan outcome.

No outcome transfer from 2012 to 2017 was found. Outcome transfer elsewhere: `weinzierl2025transfer` (Table 9), AUC .711 without target training and .775 with it.

**5. Do XGBoost or logistic regression still beat deep models?** For outcome, often yes. XGBoost is best in 15 of 24 tasks, but its lead over RF and logistic regression is not significant (`teinemaa2019outcome`, Table 8 and Fig. 5). `stevens2022guidelines` (Table 2) ranks logistic regression highest, on logs other than BPI 2012 and 2017. `kratsch2020comparison` disagrees. For next activity, sequence models win (`fertig2026revisiting`, Table 3).

**6. ProcessTransformer and SPICE.** ProcessTransformer reports 85.20% next-activity accuracy on BPI 2012, tied with an older LSTM (Table 3). SPICE reproduces next activity at .830 against .852, but the time tasks are much worse (Table 4). In its own benchmark both LSTMs beat ProcessTransformer on BPI 2012 (.877 and .869 against .830, Table 5). SPICE uses a different split, so part of the gap may come from that. It has no outcome task, and its results table has no BPI 2017.

**7. SiamSA-PPM.** It masks nothing and predicts no future. It makes two augmented versions of a prefix and trains one to predict the other's embedding, with an EMA target. It uses activity labels only.

| BPI task | SiamSA-PPM | Best baseline |
|---|---|---|
| 2012 next activity (Table 2) | 79.48 | 83.47 |
| 2017 next activity (Table 2) | 85.65 | 88.77 |
| 2012 approved / declined / cancelled (Table 3) | 73.58 / 80.04 / 75.39 | 75.43 / 80.86 / 75.76 |

It reports accuracy only, and no BPI 2017 outcome. We read the released code without running it and found:

- the encoder is frozen in the downstream scripts, contrary to the paper;
- prefixes include the full trace, so the label event is visible. In the released sepsis files this affects 885 of 10,064 training prefixes and 202 of 2,552 test prefixes;
- the journal version's repository has the same two issues;
- neither repository has a licence.

We did not inspect the processed BPI 2012 data. The baseline should be re-implemented with corrected prefixes, not copied.

## 6. Threats to our novelty

1. **"First latent-prediction objective on BPI logs" is not available.** `vanstraten2025siamsa` already uses BYOL there. Only future-state prediction remains open.
2. **"First JEPA on discrete event sequences" is not available.** `math2026desjepa` and several health-record papers did this in 2026.
3. **"Useful with few labels" is partly taken.** `folino2022semisupervised` covers outcome prediction with few labels, and `petersen2026hepa` covers JEPA with few labels.
4. **The hypothesis may be wrong.** `gupta2026jepaehr` found JEPA worse than masked modelling in a closely matched setting.
5. **The field is moving fast.** The closest JEPA papers date from January to October 2026. The search should be repeated before submission.

## 7. Limits of this search

- Five planned arXiv strings and one added JEPA string never ran. OpenAlex and web search covered similar themes, but arXiv coverage is incomplete, mainly for transfer, outcome and general event sequences.
- Many arXiv entries were confirmed on the abstract page, not through the API. The CSV notes say which.
- `kratsch2020comparison` and the two Berti papers were not available in full.
- `vanluijken2024transfer`, `chatziminas2026transfer`, `chen2022bert`, `long2026aligning`, `berti2026icfm`, `kappel2023augmentation` and `dekoninck2018act2vec` have no abstract in Crossref and were judged by title. The first three could contain BPI transfer results, so they should be checked by hand.
- A 2026 paper on representation learning in predictive process monitoring (doi 10.18420/inf2026_122) appeared in OpenAlex but could not be opened. It is not in the CSV.
- "Read in full" means the full text was retrieved and the fields taken from it. Appendices were not all read.
- Repository checks covered files, licence and dates. No code was run. The SPICE repository did not respond.
- The 4TU website was in maintenance, so dataset details come from DataCite and the Figshare API.
