# Pilot paused, 2026-12-27 20:56 CET

Paused at the author's request. The Ollama server was left running for the manager to stop. No model was deleted.

## State

| Phase | Runs | State |
|---|---|---|
| `choice_qwen` (9B), `choice_gemma`, `choice_ministral` | 54/54 each | complete |
| `main_small` (block A) | 162/324 | in progress; last completed run was number 162 (`random`, `analytics-117`). Exactly half the schedule: 3 of 6 passes |
| `main_large` (block B: `llm_supervisor` repeat 1, `llm_supervisor_large`) | 0/108 | not started |
| `choice_qwen4b`, `choice_qwen2b` (4 arms, 27 tasks) | 0/108 each | not started; the 4B model is not downloaded (3.3 GB) |
| Projection, `testbed/PILOT.md`, final `make test`, final report | | not done |

Checked at the pause: no duplicate run ids, no partial records, and step counts match every run record.
The run in flight finished; the next one had only just started and wrote nothing.

## Resuming is safe

The runner rebuilds the same schedule from the config and skips every run id already in `runs.jsonl`,
which is written last for each run. Nothing is repeated or counted twice, as long as seed, tasks, offset and
arms in `configs/testbed_pilot.yaml` stay unchanged. Each resume adds a line to `manifest.jsonl`.
Do not edit `testbed/{llm,prompts,system,workbench}.py` or `src/eventjepa/router.py` first.

## Commands, from the repository root

    # 0. server, if it is not running. Always this script: it turns off a cache that would leak between runs
    nohup sh testbed/serve.sh > runs/ollama_server.log 2>&1 &

    # 1. all remaining phases, one at a time, each only when memory allows; pulls the 4B model by itself
    nohup uv run python -m testbed.memory_queue --config configs/testbed_pilot.yaml \
        --phases main_small main_large choice_qwen4b choice_qwen2b > runs/pilot/queue_stdout.log 2>&1 &

    # or a single phase, without the memory check (4B needs: ollama pull qwen3.5:4b-q4_K_M)
    uv run python scripts/run_testbed.py --config configs/testbed_pilot.yaml --phases main_small
    #   likewise --phases main_large | choice_qwen4b | choice_qwen2b

    # 2. all tables including ceiling check and projection -> runs/pilot/tables.md (no model needed)
    uv run python scripts/run_testbed.py --config configs/testbed_pilot.yaml --report-only

    # 3. write testbed/PILOT.md by hand from tables.md, then: make test

    # Separate, scheduled by the manager on a quiet machine: 100 tasks, two repeats, fresh folder
    uv run python scripts/ceiling_check.py

The pilot's own ceiling check is `llm_supervisor` repeat 0 (block A) and repeat 1 (block B); it needs both.
Progress: `runs/pilot/run.log` and `runs/pilot/memory_queue.log`.
Rough time left, at the speeds seen: block A 105 min, block B about 60 min, small workers under 2 h.

## Memory (sampled every minute, 19:34 to 20:56, block A)

- Model processes: 9B at 32k context, highest sample 8.07 GB; 2B at 8k context, 1.04 GB, plus about 1.2 GB of
  mapped weight files. About 9.1 GB together, 10.3 GB with mapped files.
- Rest of the laptop: 2.2 to 6.6 GB available; swap in use 2.6 to 10.4 GB, with constant swapping.
- **Block A so far ran under memory pressure; mark its timings as such in PILOT.md.**
- Block B needs about 16.4 GB available before any model is loaded. At 19:11 the server refused to hold both models.

## A later session must know

- Author decisions: `qwen3.5:9b-q4_K_M` is the primary worker, fixed 2026-12-27 after the model-choice phases. 4B and 2B
  workers are a robustness axis. At most two models resident, one GPU job at a time.
- Model choice (27 tasks; single agent / supervisor success; routing share of time): Qwen 9B 63% / 56%, 8.6%; Gemma 12B
  67% / 67%, 13.6%; Ministral 8B 19% / 33%, 14.5%. The routing share depends on the worker.
- Cuts from the brief: 27 tasks instead of 40 for model choice, 54 instead of 100 for the main phases.
- Context: 16k in the model-choice phases, 32k for the worker in blocks A and B. One 9B choice run failed on a 16k overflow.
- Choice phases ran on an older source hash than block A, because the hash rule and context option in `runner.py` changed.
  Prompts, tools and the system were not changed; `worker_hashes` in each manifest confirms the prompts.
- Block A will have run in two sessions. The three passes done and the three left are each balanced over conditions.
- `all-minilm` was pulled to this server at 18:52 and used once at 19:00, during `choice_ministral`; not by this pilot.
- Ground truth v2 (2026 corrections). Doing nothing scores 124 of 690: 122 empty plus 2 whose action changes nothing.
- Unused models that can be deleted: `qwen3.5:9b` (7.6 GB) and `qwen3.5:2b` (3.1 GB), the builds without `-q4_K_M`.
- The router's choice is in the `selected` field of routing steps.
