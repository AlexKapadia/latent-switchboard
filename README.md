# eventjepa

Tests whether a small transformer trained with a JEPA objective on event logs and agent traces learns useful workflow-state embeddings. Work in progress: only synthetic data has been run so far.

## Set-up

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11.

```
uv sync
make test
make smoke
```

`make smoke` runs `configs/smoke.yaml` on the CPU, writes `runs/smoke/`, and checks the results. The other targets fail with "not implemented yet" until their stage is built, so `make all` fails too.

## Layout

- `src/eventjepa/data.py`: event logs, synthetic generator, XES loader, temporal split, features
- `src/eventjepa/model.py`, `objectives.py`, `train.py`: encoder, predictor, loss terms, pretraining
- `src/eventjepa/probe.py`, `baselines.py`, `metrics.py`: evaluation
- `src/eventjepa/router.py`: router interface and two floor baselines
- `src/eventjepa/pipeline.py`: configuration to result rows
- `scripts/run_experiment.py --config configs/<name>.yaml`: one experiment

## Conventions

- Cases are split by start time. In strict mode, training cases with any event after the split time are dropped; validation cases may still overlap the test period.
- Vocabularies and time scaling are fitted on the training split only.
- The probe and baselines use a labelled fraction of the training split, but model selection uses all validation labels.
- `wall_seconds` for JEPA rows includes pretraining, which is shared by all JEPA rows of a seed.
- `collapsed` is null for methods without JEPA pretraining. An undefined metric is null.
- `results/` is for real data only; the runner refuses to write synthetic rows there.
