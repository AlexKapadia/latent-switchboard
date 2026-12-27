# References report

Written by `scripts/make_refs.py`. Metadata fetched 2026-12-27.

| | Count |
|---|---:|
| Keys to cover | 151 |
| Entries in `refs.bib` | 151 |
| Published version used | 44 |
| Preprint only | 84 |
| Datasets | 15 |
| No persistent identifier (excluding datasets) | 4 |
| Needs a human check (OpenReview) | 4 |
| Not resolved, no entry | 0 |

## Last network check (`scripts/check_refs.py`)

EXCEPTION 1, MATCH 138, NO_IDENTIFIER 8, UNCHECKABLE 4.

- `aftraj2026dataset` NO_IDENTIFIER: URL answers (HTTP 200)
- `enterprisejepa2026` UNCHECKABLE: browser check https://openreview.net/forum?id=PQw4BecKzn
- `imas2026economics` NO_IDENTIFIER: URL answers (HTTP 200)
- `lecun2022path` UNCHECKABLE: browser check https://openreview.net/forum?id=BZ5a1r-kVsf
- `maadbenchfull2026dataset` NO_IDENTIFIER: URL answers (HTTP 200)
- `mastdata2025dataset` NO_IDENTIFIER: URL answers (HTTP 200)
- `qian2026foresight` EXCEPTION: arxiv:authors
- `relay2026` UNCHECKABLE: browser check https://openreview.net/forum?id=0XTyMGNG5R
- `sejepaevents2026` UNCHECKABLE: browser check https://openreview.net/forum?id=ZKk5oRN4qm
- `semanticrouter` NO_IDENTIFIER: URL answers (HTTP 200)
- `switchyard` NO_IDENTIFIER: URL answers (HTTP 200)
- `whowhen2025dataset` NO_IDENTIFIER: URL answers (HTTP 200)
- `workbench2024dataset` NO_IDENTIFIER: URL answers (HTTP 200)

## Needs a human check

OpenReview requires a browser check, so no script has confirmed these. The three submissions were built from the matrix record. Open each page, compare the title, authors and year, and see whether the ICLR 2027 decisions (due 16 December 2026 on the ICLR dates page, see `literature/spotcheck_report.md`) changed the status or revealed the authors.

- `enterprisejepa2026`: Enterprise-JEPA: Learning Latent Tool-Use Dynamics for Efficient Agent Planning, Anonymous, 2026, https://openreview.net/forum?id=PQw4BecKzn
- `lecun2022path`: A Path Towards Autonomous Machine Intelligence, Yann LeCun, 2022, https://openreview.net/forum?id=BZ5a1r-kVsf
- `relay2026`: ReLay: Are We Ready for Latent Routing for Multi-Agent Systems?, Anonymous, 2026, https://openreview.net/forum?id=0XTyMGNG5R
- `sejepaevents2026`: SE-JEPA: Learning Representations of Structured Event Sequences via Latent Prediction, Anonymous, 2026, https://openreview.net/forum?id=ZKk5oRN4qm

`lecun2022path`: author, title and year come from Semantic Scholar's public API (no key). OpenAlex has no record of it. The index gives no version, venue or OpenReview identifier, so the entry states no version, and the link rests on the identifier in the matrix, which came from a web search.

## Not resolved

These keys have no entry, so `make refs` fails until each is resolved or no longer cited.

None.

## No persistent identifier

- `imas2026economics`: https://institute.deepmind.com/essays/the-economics-of-intelligence/
- `ord2026swarm`: https://www.lesswrong.com/posts/6cb7qd3RSkgnviCpf/swarm-scaling
- `semanticrouter`: https://github.com/aurelio-labs/semantic-router
- `switchyard`: https://github.com/NVIDIA-NeMo/Switchyard

## One paper, two cited keys

Both keys have an entry. The paper should use the first, or the work is listed twice.

- `gupta202629528` and `gupta2026jepaehr`
- `kim2025scaling` and `kim2025scalingagents`
- `math202638445` and `math2026desjepa`

## Differences from the matrix

Titles are compared after normalisation. Similarity is in brackets.

- `agrawal2025metaorch` year: matrix 2025; now 2026 (published)
- `chae2024wma` year: matrix 2024; now 2025 (published)
- `kratsch2020comparison` year: matrix 2020; now 2021 (published)
- `lin2025supervisoragent` year: matrix 2025; now 2026 (published)
- `lu2025routerarena` year: matrix 2025; now 2026 (published)
- `nielsen2025conductor` year: matrix 2025; now 2026 (published)
- `oyamada2025llm` year: matrix 2025; now 2027 (published)
- `semanticrouter` year: matrix 2026; now 2023 (none)
- `shen2025masc` year: matrix 2025; now 2026 (published)
- `stevens2022guidelines` year: matrix 2022; now 2024 (published)
- `switchyard` title (0.62): matrix "NVIDIA NeMo Switchyard"; now "Switchyard"
- `vanstraten2025siamsa` year: matrix 2025; now 2026 (published)
- `weytjens2021leakage` year: matrix 2021; now 2022 (published)
- `weytjens2026goliath` year: matrix 2026; now 2027 (published)
- `xu2025trinity` year: matrix 2025; now 2026 (published)
- `zou2025latentmas` year: matrix 2025; now 2026 (published)

## Published and arXiv author lists differ

- `qian2026foresight`: published "Qian, Cheng and Acikgoz, Emre Can and Li, Bingxuan and Chen, Xiusi and Zhang, Yuji and He, Bingxiang and Luo, Qinyu and Tur, Gokhan and Hakkani-Tür, Dilek and Li, Yunzhu and Ji, Heng"; arXiv "Cheng Qian; Emre Can Acikgoz; Bingxuan Li; Xiusi Chen; Yuji Zhang; Bingxiang He; Qinyu Luo; Dilek Hakkani-Tür; Gokhan Tur; Yunzhu Li; Heng Ji"

## Proposed corrections to the matrix

Columns as in `literature/corrections.csv`. Nothing has been applied.

| key | field | severity | correction | source |
|---|---|---|---|---|
| lecun2022path | url | WRONG | The url is not the paper. It is a slide deck headed 'Paper Review by Hongzheng Wang'. Use https://openreview.net/forum?id=BZ5a1r-kVsf. | first slide and PDF metadata of the url |
| weinzierl2025transfer | notes | CAVEAT | The journal has published a correction to this article, doi:10.1007/s12599-026-00988-0. We have not read it. | Crossref record of the correction |
| lamas2026latency | identifier | CAVEAT | The arXiv comment says this submission was intended as an update of arXiv:2601.10560 and that later updates will appear there. Cite arXiv:2601.10560. | arXiv comment of 2607.13359 |
| agrawal2025metaorch | year | MINOR | 2026, not 2025: the published version. | doi:10.1007/978-3-032-18477-1_55 |
| chae2024wma | year | MINOR | 2025, not 2024: the published version. | https://proceedings.iclr.cc/paper_files/paper/2025/hash/a00548031e4647b13042c97c922fadf1-Abstract-Conference.html |
| kratsch2020comparison | year | MINOR | 2021, not 2020: the published version. | doi:10.1007/s12599-020-00645-0 |
| lin2025supervisoragent | year | MINOR | 2026, not 2025: the published version. | https://proceedings.iclr.cc/paper_files/paper/2026/hash/b86a195e70f27017c514fa0e5f80595f-Abstract-Conference.html |
| lu2025routerarena | year | MINOR | 2026, not 2025: the published version. | https://proceedings.iclr.cc/paper_files/paper/2026/hash/4987bb24bc53c198785922d1bd9e18cf-Abstract-Conference.html |
| nielsen2025conductor | year | MINOR | 2026, not 2025: the published version. | https://proceedings.iclr.cc/paper_files/paper/2026/hash/dbb8193ad7e6fcbc7bb62ed9ee835110-Abstract-Conference.html |
| oyamada2025llm | year | MINOR | 2027, not 2025: the published version. | doi:10.1007/978-3-032-18408-5_25 |
| semanticrouter | year | MINOR | 2023, not 2026: the year the repository was created. | https://github.com/aurelio-labs/semantic-router |
| shen2025masc | year | MINOR | 2026, not 2025: the published version. | doi:10.18653/v1/2026.findings-acl.1168 |
| stevens2022guidelines | year | MINOR | 2024, not 2022: the published version. | doi:10.1016/j.ejor.2023.09.010 |
| vanstraten2025siamsa | year | MINOR | 2026, not 2025: the published version. | doi:10.1007/978-3-032-15538-2_5 |
| weytjens2021leakage | year | MINOR | 2022, not 2021: the published version. | doi:10.1007/978-3-030-94343-1_2 |
| weytjens2026goliath | year | MINOR | 2027, not 2026: the published version. | doi:10.1007/978-3-032-37877-4_19 |
| xu2025trinity | year | MINOR | 2026, not 2025: the published version. | https://proceedings.iclr.cc/paper_files/paper/2026/hash/727658ad24ba28e02dffd379bdc69448-Abstract-Conference.html |
| zou2025latentmas | year | MINOR | 2026, not 2025: the published version. | https://proceedings.mlr.press/v306/zou26k.html |
| gupta202629528 | key | MINOR | The same paper is also cited as gupta2026jepaehr. Keep gupta202629528. | literature/matrix.csv, merged key |
| kim2025scaling | key | MINOR | The same paper is also cited as kim2025scalingagents. Keep kim2025scaling. | literature/matrix.csv, merged key |
| math202638445 | key | MINOR | The same paper is also cited as math2026desjepa. Keep math202638445. | literature/matrix.csv, merged key |

## Published versions used

- `agrawal2025metaorch`: Pattern Recognition and Machine Intelligence, 2026, 10.1007/978-3-032-18477-1_55
- `cai2026mata`: International Conference on Learning Representations, 2026, https://proceedings.iclr.cc/paper_files/paper/2026/hash/e1194b07221de8783a02087bb899d69f-Abstract-Conference.html
- `cemri2025mast`: Advances in Neural Information Processing Systems 38, 2025, 10.52202/085713-4082
- `chae2024wma`: International Conference on Learning Representations, 2025, https://proceedings.iclr.cc/paper_files/paper/2025/hash/a00548031e4647b13042c97c922fadf1-Abstract-Conference.html
- `chatziminas2026transfer`: Advanced Data Analytics, Machine Learning and AI in Business, 2026, 10.1007/978-3-032-23493-3_27
- `chen2022bert`: Knowledge-Based Systems, 2022, 10.1016/j.knosys.2022.109603
- `dang2025puppeteer`: Advances in Neural Information Processing Systems 38, 2025, 10.52202/085713-5502
- `garicano2000hierarchies`: Journal of Political Economy, 2000, 10.1086/317671
- `hu2025processgfm`: Mathematics, 2025, 10.3390/math13243991
- `ju2026avoidable`: Proceedings of the National Academy of Sciences, 2026, 10.1073/pnas.2606267123
- `kratsch2020comparison`: Business \& Information Systems Engineering, 2021, 10.1007/s12599-020-00645-0
- `li2026discriminative`: Findings of the Association for Computational Linguistics: EMNLP 2026, 2026, 10.18653/2026.findings-emnlp.2401
- `li2026llmrouterbench`: Findings of the Association for Computational Linguistics: ACL 2026, 2026, 10.18653/v1/2026.findings-acl.1881
- `li2026progrouter`: Findings of the Association for Computational Linguistics: EMNLP 2026, 2026, 10.18653/2026.findings-emnlp.156
- `lin2025supervisoragent`: International Conference on Learning Representations, 2026, https://proceedings.iclr.cc/paper_files/paper/2026/hash/b86a195e70f27017c514fa0e5f80595f-Abstract-Conference.html
- `lu2025routerarena`: International Conference on Learning Representations, 2026, https://proceedings.iclr.cc/paper_files/paper/2026/hash/4987bb24bc53c198785922d1bd9e18cf-Abstract-Conference.html
- `malone1994coordination`: ACM Computing Surveys, 1994, 10.1145/174666.174668
- `nielsen2025conductor`: International Conference on Learning Representations, 2026, https://proceedings.iclr.cc/paper_files/paper/2026/hash/dbb8193ad7e6fcbc7bb62ed9ee835110-Abstract-Conference.html
- `oyamada2025llm`: Process Mining Workshops, 2027, 10.1007/978-3-032-18408-5_25
- `patil2025bfcl`: International Conference on Machine Learning, 2025, https://proceedings.mlr.press/v267/patil25a.html
- `qian2026foresight`: Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 2026, 10.18653/v1/2026.acl-long.623
- `rajib2026gated`: Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing, 2026, 10.18653/2026.emnlp-main.1735
- `ramesh2025activations`: International Conference on Machine Learning, 2025, https://proceedings.mlr.press/v267/ramesh25a.html
- `ratnakar2026latentgate`: Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 6: Industry Track), 2026, 10.18653/v1/2026.acl-industry.153
- `rederef2026`: 2026 IEEE 50th Annual Computers, Software, and Applications Conference (COMPSAC), 2026, 10.1109/compsac69091.2026.00034
- `ruan2026aorchestra`: International Conference on Machine Learning, 2026, https://proceedings.mlr.press/v306/ruan26e.html
- `sharma2026llmfavor`: Proceedings of the 2026 ACM Conference on Fairness, Accountability, and Transparency, 2026, 10.1145/3805689.3806505
- `shen2025masc`: Findings of the Association for Computational Linguistics: ACL 2026, 2026, 10.18653/v1/2026.findings-acl.1168
- `stevens2022guidelines`: European Journal of Operational Research, 2024, 10.1016/j.ejor.2023.09.010
- `styles2024workbench`: First Annual Conference on Language Modeling (COLM 2024), 2024, 10.52202/087200-0239
- `sun2026collabtax`: Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing, 2026, 10.18653/2026.emnlp-main.2031
- `tango1998equivalence`: Statistics in Medicine, 1998, 10.1002/(sici)1097-0258(19980430)17:8<891::aid-sim780>3.0.co;2-b
- `teinemaa2019outcome`: ACM Transactions on Knowledge Discovery from Data, 2019, 10.1145/3301300
- `vanstraten2025siamsa`: Cooperative Information Systems, 2026, 10.1007/978-3-032-15538-2_5
- `wang2025anymac`: Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, 2025, 10.18653/v1/2025.emnlp-main.584
- `weinzierl2025transfer`: Business \& Information Systems Engineering, 2025, 10.1007/s12599-025-00969-9
- `weytjens2021leakage`: Business Process Management Workshops, 2022, 10.1007/978-3-030-94343-1_2
- `weytjens2026goliath`: Business Process Management Forum, 2027, 10.1007/978-3-032-37877-4_19
- `xu2025trinity`: International Conference on Learning Representations, 2026, https://proceedings.iclr.cc/paper_files/paper/2026/hash/727658ad24ba28e02dffd379bdc69448-Abstract-Conference.html
- `yadav2026cooperative`: International Conference on Machine Learning, 2026, https://proceedings.mlr.press/v306/yadav26a.html
- `yue2025masrouter`: Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 2025, 10.18653/v1/2025.acl-long.757
- `zhang2025whowhen`: International Conference on Machine Learning, 2025, https://proceedings.mlr.press/v267/zhang25cq.html
- `zhang2026evoroute`: Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 2026, 10.18653/v1/2026.acl-long.1771
- `zou2025latentmas`: International Conference on Machine Learning, 2026, https://proceedings.mlr.press/v306/zou26k.html

## Preprint entries whose arXiv record names a venue

No publisher metadata was found for these, so the entry stays `@misc`. The text is the arXiv comment or journal reference.

- `bardes2021vicreg`: Accepted at ICLR 2022
- `chen2026routingoracle`: Transactions on Machine Learning Research, 2026
- `cheng2026causalaudit`: Extended version of the AAAI-27 paper of the same title. v3: body matches the camera-ready version; archived GSM8K and ARC-Challenge outputs rescored after two answer-parser fixes, one verdict changes (Mistral-Nemo-12B ARC-Challenge). 23 pages, 5 figures, 12 tables
- `cho2026automata`: Accepted at NeurIPS 2026. 43 pages, 17 figures
- `choudhary2026leanjepa`: Accepted to MathNLP @ EMNLP 2026
- `gonuguntla2026replay`: 8 pages, 3 figures. Accepted at the Conference on Language Modeling 2026. Code: https://github.com/AshrithaG/replay-gap Data: https://huggingface.co/datasets/ashritha0907/replay-gap-trajectories
- `kaplowitz2026majepa`: PhysUnderstand workshop at NeurIPS 2026
- `laitenberger202635332`: Published as a conference paper at ICLR 2027. 29 pages, 7 figures, 17 tables
- `lamas2026latency`: This submission was intended to be an updated version of arXiv:2601.10560. Any subsequent updates will appear there
- `math202638445`: NeurIPS 2026 Workshop: Foundation Models for Temporal Systems: From Forecasting to World Modeling
- `math2026desjepa`: NeurIPS 2026 Workshop: Foundation Models for Temporal Systems: From Forecasting to World Modeling
- `petersen2026hepa`: Spotlight at FMSD, ICML 2026. Code: https://github.com/Forgis-Labs/HEPA
- `zeng2026lossless`: Accepted at AAAI 2027
- `zhang2026agentforesight`: Accepted by NeurIPS 2026
- `zhu2026fabloc`: 20 pages, 7 figures. Accepted by AAAI-27

## Preprints

`adarsh2026erpjepa`, `atil2024nondeterminism`, `bardes2021vicreg`, `bjarnason2026randomness`, `boukhari202605173`, `cai2025agentbalance`, `chen2026routingoracle`, `cheng2026causalaudit`, `cheng2026workflowops`, `cho2026automata`, `choudhary2026leanjepa`, `comi202614080`, `controlflowtax2026`, `critiqueroute2026`, `cui2026rsianything`, `decisionbench2026`, `delarubia2026identical`, `deorch202607556`, `dinh202623531`, `dubey2026realtime`, `esfandyaridoulabi2026disentangling`, `fievet2026whyhard`, `garg2026unsolvability`, `gazzaev2026csjepa`, `gonuguntla2026replay`, `grade202610836`, `gu2024webdreamer`, `guan2026symphony`, `gupta202629528`, `gupta2026jepaehr`, `halo202621740`, `handoffcurves2026`, `hao2026bigmas`, `hofman2023prereg`, `imas2026organizing`, `jiang2026ceramoa`, `kaplowitz2026majepa`, `kim2025scaling`, `kim2025scalingagents`, `kondapalli2026slm`, `laitenberger202635332`, `lamas2026latency`, `lee2026tasktype`, `levy2026tabagent`, `li2025llmreval`, `li2026handoff`, `liu2026beyondtokens`, `lu2026routingplateau`, `ma2026maadbench`, `maes202619312`, `math202638445`, `math2026desjepa`, `miller2024errorbars`, `petersen2026hepa`, `reddy202616795`, `rodrigogines2026agenticjepa`, `sengupta202615394`, `sherawat2026probing`, `shlomi2026embedplan`, `stritzel2025spice`, `styles2026workbenchrevisited`, `sun2026routeguard`, `tao2026latentcommbench`, `tomasev2026delegation`, `wang2025strmac`, `wang2026guijepa`, `wang2026misguided`, `wang2026skillorchestra`, `wu202628350`, `xu2026auditing`, `xu2026meterrouter`, `xu2026oneflow`, `yagubyan2026sampling`, `yang2026latentlens`, `yang2026twinrouterbench`, `yu2026harnessworld`, `zeng2026lossless`, `zettl2026coordinationtax`, `zhang2026agentforesight`, `zhang2026agentsov`, `zhang2026latentaudit`, `zhang2026supplychainjepa`, `zhao2026agentblackbox`, `zhu2026fabloc`

## Limits

- DBLP was not used: it answers scripts with a bot-check page (HTTP 202).
- OpenReview was not used: record pages and the record API require a browser check. Papers published only there (TMLR, some workshops) therefore stay preprints here even when the arXiv comment names the venue.
- ICLR 2022 has no volume at proceedings.iclr.cc, NeurIPS 2026 none at proceedings.neurips.cc.
- The ICLR and PMLR links in `PROCEEDINGS` came from one title search of the volume indexes on 2026-12-27. A paper whose title changed a lot before publication would be missed there and in the Crossref search.
- `check_refs.py` compares title, authors and year. Volume, pages and publisher come from the same records but are not compared a second time. The checker and the builder share their response parsers.
- Springer gives a print year of 2027 for two chapters from 2025 and 2026 workshops (`oyamada2025llm`, `weytjens2026goliath`). The entries follow the publisher.
- Hugging Face and GitHub creators are account names, because the hosts state no author names.
- Cached Crossref records omit reference lists, abstracts and affiliations; cached web pages keep only their metadata tags.
