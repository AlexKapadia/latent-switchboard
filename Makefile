.PHONY: all data data-ext test smoke experiments figures lean refs paper

all: test smoke experiments figures lean refs paper

test:
	uv run pytest -q

# Old smoke output is removed so that the check only sees this run.
smoke:
	rm -f runs/smoke/results.jsonl runs/smoke/train_log.jsonl
	uv run python scripts/run_experiment.py --config configs/smoke.yaml
	uv run python scripts/check_smoke.py

# Downloads what is missing, verifies every checksum, then writes data/processed/ and data/stats/.
data:
	uv run python scripts/download_data.py bpic2012 bpic2017 sepsis traffic_fines
	uv run python scripts/data_stats.py

# The extended set of logs (data/README_extended.md). Reports, and fails on, any file it cannot get.
data-ext:
	uv run python scripts/download_data_ext.py hospital_billing bpic2019 bpic2015 bpic2020_domestic bpic2020_international bpic2020_prepaid bpic2020_payments bpic2020_permits bpic2018 bpic2011
	uv run python scripts/data_stats_ext.py

# The extended agent-side data (data/TRACES_EXTENDED.md): 2.1 GB to download.
.PHONY: data-traces-ext
data-traces-ext:
	uv run python scripts/download_traces_ext.py
	uv run python scripts/make_trace_splits_ext.py
	uv run python scripts/trace_stats_ext.py

experiments:
	@echo "not implemented yet (Stage 7)"; exit 1

figures:
	@echo "not implemented yet (Stage 10)"; exit 1

# Fetches the prebuilt Mathlib cache (several GB on first use), then builds and checks
# for sorry, admit and non-standard axioms.
lean:
	cd lean && lake exe cache get
	bash lean/check.sh

refs:
	uv run python scripts/check_refs.py

paper:
	@echo "not implemented yet (Stage 13)"; exit 1
