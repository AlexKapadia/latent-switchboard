.PHONY: all test smoke experiments figures lean refs paper

all: test smoke experiments figures lean refs paper

test:
	uv run pytest -q

# Old smoke output is removed so that the check only sees this run.
smoke:
	rm -f runs/smoke/results.jsonl runs/smoke/train_log.jsonl
	uv run python scripts/run_experiment.py --config configs/smoke.yaml
	uv run python scripts/check_smoke.py

experiments:
	@echo "not implemented yet (Stage 7)"; exit 1

figures:
	@echo "not implemented yet (Stage 10)"; exit 1

lean:
	@echo "not implemented yet (Stage 11)"; exit 1

refs:
	@echo "not implemented yet (Stage 12)"; exit 1

paper:
	@echo "not implemented yet (Stage 13)"; exit 1
