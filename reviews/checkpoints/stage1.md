# Checkpoint: Stage 1 (literature review)

Date: 2026-12-27. Written for Alex. Under the autonomy instruction the work continued without waiting for approval.

## What to read

1. `literature/novelty.md`: the gap, the three closest papers, what cannot be claimed.
2. `literature/review.md`: synthesis by topic (in preparation when this checkpoint was written).
3. `literature/matrix.csv`: every screened paper.

## Numbers

- 514 unique papers screened, 204 read in full, 20 excluded (targets: 150 and 50).
- 550 of 550 rows that carry an arXiv ID or DOI match the registry on title, first author and year (`literature/verification_report.csv`).
- Independent spot-check of 40 extracted claims: 33 confirmed, 5 minor slips, 2 interpretive errors, none unsupported (`literature/spotcheck_report.md`, corrections in `literature/corrections.csv`).

## Seed list from the brief

Every arXiv identifier in the brief resolved to the stated title. Corrections: "LangChain Switchyard" is NVIDIA NeMo Switchyard and routes models, not agents. One author is "Gavrilov", not "Garvilov". MA-JEPA has a NeurIPS 2026 workshop listing under a different title with different headline numbers. The brief's sentence about LLM reviewers is not supported as worded; supported wording is in `literature/topics/t8_eval_method.md`, question 5.

## Competitors and code availability

Full table: `literature/topics/t1_routing.md`, question 2. In short:

| Competitor | Public code | Can it run here (untested judgement) |
|---|---|---|
| MasRouter | Yes, Apache-2.0 | Router yes; needs a local model pool |
| SkillOrchestra | Yes, Apache-2.0 | Orchestrator yes; published model pools no |
| Stop Wasting Your Tokens (SupervisorAgent) | Yes, Apache-2.0 | Possibly, with smaller models |
| AgentBalance | Yes, no licence | Router yes; full pool no |
| AOrchestra | Yes, Apache-2.0; no training code seen | Unlikely |
| Symphony-Coord, SLM routers, WorkflowOps, ProgRouter, MeterRouter, the Conductor | No code link found | Reimplementation only |
| EvoRoute | Repository link returned 404 | No |

WorkflowOps exists, but it is only partly as the brief describes: it plans the whole workflow before execution, and its LLM step creates new agents, it does not re-route.

## Recommendation: proceed, narrowed

The gap is narrow. Routing from a learned embedding, replacing an LLM decision with a small model, and choosing from per-candidate JEPA predictions are all published. What we did not find is a JEPA objective routing between LLM agents, or a matched-control test of whether that objective adds anything. The closest controlled studies in other settings mostly find that it does not.

The study is narrowed to: a matched-control test of the JEPA objective for agent routing (H2), a pre-registered measurement of what routing can save (ceiling and headroom, H1), the first JEPA results we know of on BPI 2012 and 2017 under a strict split (H3, H4), and a within-task replication of failure detection (H5). The aim is still to build the best framework we can in a development phase, then test it frozen.

## Needs a human

- ReLay (ICLR 2027 submission, "Are We Ready for Latent Routing for Multi-Agent Systems?"): only the abstract could be read. If it routes agents from predicted next-state embeddings, our main novelty claim falls.
- A 2022 Hasselt master thesis on transfer for process outcome prediction, and two transfer papers, could not be opened.
- Nature, Science and COPE authorship-policy pages could not be opened by automated clients.
