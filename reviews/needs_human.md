# Points that need a human

This file collects what no script or simulated reviewer can settle. It grows as the project goes on and is finalised in Stage 14.

## Sources to open by hand

OpenReview blocks automated access with a browser check, so these four bibliography entries could not be confirmed by `scripts/check_refs.py` (they are listed in `paper/refs_exceptions.csv`):

- `relay2026`, "ReLay: Are We Ready for Latent Routing for Multi-Agent Systems?", https://openreview.net/forum?id=0XTyMGNG5R. The closest competing work found. Only its abstract was read. Check the full paper, its decision, and whether the authors are now named.
- `enterprisejepa2026`, "Enterprise-JEPA: Learning Latent Tool-Use Dynamics for Efficient Agent Planning", https://openreview.net/forum?id=PQw4BecKzn.
- `sejepaevents2026`, "SE-JEPA: Learning Representations of Structured Event Sequences via Latent Prediction", https://openreview.net/forum?id=ZKk5oRN4qm. Check which datasets it uses.
- `lecun2022path`, "A Path Towards Autonomous Machine Intelligence", https://openreview.net/forum?id=BZ5a1r-kVsf. Author, title and year come from an index; the page itself was not checked.

Also from the literature review (`reviews/checkpoints/stage1.md`): a 2022 Hasselt master thesis and two transfer papers that could not be opened; the Nature, Science and COPE policy pages on AI authorship, which were unreachable.

## Corrections not read

- `weinzierl2025transfer`: the journal published a correction (doi:10.1007/s12599-026-00988-0). We have not read it.

## Rights and licences

- Several public trace sets contain text produced by commercial models. The dataset licences are permissive, but the Nebius card says users must check each provider's terms. We redistribute none of this text; a human should confirm that analysing it and reporting statistics is within those terms.
- The 4TU event logs are under 4TU's general terms of use (non-commercial, cite, notify 4TU of publications). 4TU should be notified when the paper is public.
- Who&When: licence as recorded in `data/TRACES.md`.
