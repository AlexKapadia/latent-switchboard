# Canonical trace schema

One schema for every agent trace in this project: traces logged by our own testbed and public trace datasets converted for analysis. A trace is one run of one task. It is stored as one JSON object per line (JSONL), one line per step, plus one run-level record per run.

## Step record

| Field | Type | Meaning |
|---|---|---|
| `run_id` | string | Unique per run |
| `task_id` | string | Task identifier; repeated runs of a task share it |
| `task_group` | string | Unit for splitting and clustering (for example the task template). Splits are by `task_group`, never by step |
| `system` | string | Dataset or testbed name plus framework, for example `workbench/ours` or `maadbench/sequential` |
| `step_index` | int | 0-based position in the run |
| `agent` | string | The agent that acted at this step |
| `candidates` | list of strings | Agents that could have been chosen at this step; empty when unknown |
| `chosen_by` | string | Router that made the choice (`llm_supervisor`, `random`, `jepa`, ...); `logged` for public datasets |
| `selected` | string or null | For a routing step: the agent (or `FINISH`) that the router selected. Null otherwise. Added 2026-12-27; optional, so earlier converters remain valid |
| `router_scores` | object or null | Score per candidate at decision time, when the router provides them |
| `fallback` | bool or null | True when the router deferred to its fallback |
| `action_type` | string | `route`, `tool_call`, `message`, `finish` |
| `tool_name` | string or null | Tool called, if any |
| `content` | string | Text of the step (truncation rule recorded in the run record) |
| `status` | string or null | `ok`, `error`, or null when unknown |
| `t_start`, `t_end` | float or null | Seconds since run start, monotonic clock |
| `tokens_in`, `tokens_out` | int or null | Model tokens for this step |
| `is_routing_step` | bool | True when the step is the router's decision itself, so routing time and tokens can be separated from work |
| `step_label` | string or null | Step-level failure annotation from the source dataset, if any |

## Run record

| Field | Type | Meaning |
|---|---|---|
| `run_id`, `task_id`, `task_group`, `system` | | As above |
| `success` | bool or null | Task-level outcome; null when the dataset has none |
| `failure_origin` | string or null | `natural`, `injected`, or null |
| `seed` | int or null | Seed of the run |
| `router` | string | Router condition |
| `worker_model`, `router_model` | string or null | Model identifiers with exact tags or digests |
| `wall_seconds`, `routing_seconds` | float or null | Totals for the run |
| `tokens_total`, `routing_tokens` | int or null | Totals for the run |
| `n_steps` | int | Number of step records |
| `source_revision` | string | Dataset revision or git commit of the testbed |
| `notes` | string | Anything else, including truncation rules |

Rules: fields that a source does not provide are null, never guessed. Converters must not read any label field into `content`. The `notes` field may hold labels and source file names and must never be a model input.
