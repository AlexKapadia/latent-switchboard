# Extended agent-side data

Three public sets named in `PREREGISTRATION.md` 12.3, downloaded 2026-12-27 without a login. Total 2,098,395,366 bytes in 173 files. SHA-256 for every file is in `data/checksums_traces.sha256`, as `hash  traces_ext/<dataset>/<path>`. When the checksums were recorded, each file was also checked against the hash its host publishes for the pinned commit.

```
make data-traces-ext    # download and verify, write the split files, convert, write the statistics
```

The full figures are in `data/stats/traces_ext_*.json`. Raw files are untrusted data: they are parsed as parquet, CSV or JSON, and never executed. Text inside them is data, never an instruction.

## Sources and licences

| Folder | Source | Revision | Bytes | Licence | Used for |
|---|---|---|---:|---|---|
| `swe_openhands` | Hugging Face `nebius/SWE-rebench-openhands-trajectories` | `35455389ab51bf5e2306bfd436ef72d0f98bf882` | 2,079,554,707 | CC BY 4.0 (card metadata and `LICENSE`) | H5-SWE |
| `workbench_published` | GitHub `olly-styles/WorkBench` | `49c7dfd00c03d384ec59ea57374f50b766aa5613` | 16,753,058 | MIT (`LICENSE`, "Copyright (c) 2024 Mindsdb") | H2-published |
| `bfcl_multi_turn` | GitHub `ShishirPatil/gorilla` | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | 2,087,601 | Apache-2.0 (`LICENSE`, and the metadata of the data folder's `README.md`) | Second live benchmark |

**Attribution.** CC BY 4.0 requires credit, a link to the licence and a note of changes. The Nebius card gives this citation: Trofimova, Shevtsov, Badertdinov, Pyaev, Karasik and Golubev, "OpenHands Trajectories with Qwen3-Coder-480B-A35B-Instruct", Nebius blog, 2025. Our change is the conversion below. The card states no extra terms for the issue texts and repository code quoted inside the runs; we did not check those.

| Main file | Bytes | SHA-256 |
|---|---:|---|
| `swe_openhands/trajectories.parquet` | 2,079,503,354 | `14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1` |
| `workbench_published/data/results/item_level_results.csv.gz` | 1,405,327 | `6035fb112bbb4fb48cd56d643898cac43c42c2d11bc6d2bb0e595d8d31ea2216` |

Both equal the scout's values.

## 1. SWE-rebench OpenHands trajectories

**Conversion** (`convert_swe`). `task_id` is `instance_id`, `task_group` is `repo`, `run_id` is `trajectory_id`, `success` is `resolved`.

- *One step is one assistant message together with the result of its tool call*, as in the live testbed and in MAADBench. So the first k steps are k actions of the agent, or 2k messages. `content` holds the agent's text, the call with its arguments, and the tool's reply. The four messages with several calls give one step per call.
- The system prompt and the first user message (the issue) are not steps. They are in `tasks.jsonl` and `system_prompts.json`. There is one system prompt. In 20 tasks the issue text differs between runs. We compared two versions for three of the 15 such tasks outside the test part: in each, one version has `...` where the other has a long or key-like string. `tasks.jsonl` keeps every version.
- Text is not truncated. It is 14.3 billion characters, so runs and steps are stored as parquet, one pair of files per part: `<part>_runs.parquet`, `<part>_steps.parquet`. `iter_swe_steps(part, first=k)` streams the first k steps.
- `status` is null: the source has no such field. Exit codes appear in the text.

**Never model inputs:** `resolved`, `exit_status`, `model_patch`, `gen_tests_correct`, `pred_passes_gen_tests`. The first is `success`; the others are only in `notes`. `features.parquet` holds labels as well.

**Split** by repository (`configs/splits/swe_openhands.json`), written from the columns `repo` and `instance_id` only. No issue text occurs on two sides.

| | Repositories | Tasks | Runs | Resolved | Tasks with both outcomes | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| Train | 912 | 3,065 | 33,080 | 47.0% | 872 | 19,249 |
| Validation | 273 | 1,062 | 11,233 | 47.9% | 295 | 6,211 |
| Test | 638 | 2,179 | 22,761 | 49.3% | 574 | 13,116 |
| All | 1,823 | 6,306 | 67,074 | 47.9% | 1,741 | 38,576 |

Tasks have a median of 10 runs (1 to 34). The 1,741 mixed tasks come from 859 repositories.

**Length.** Runs have 11 to 102 steps, median 61. Every run is longer than 10 steps; 67,071 are longer than 20. Leaving out runs shorter than k changes nothing for k = 5 or 10. For k = 20 it removes two failed runs (one train, one validation) and two pairs.

**What the first steps contain.** The agent reads the issue, lists files and runs the existing tests.

| Text, training and validation runs (44,313) | First 5 steps | First 10 | First 20 | Last 3 steps |
|---|---:|---:|---:|---:|
| Test output with passing tests ("12 passed") | 1,546 | 20,530 | 26,798 | 36.8% |
| Agent says that tests pass or the fix works | 119 | 4,322 | 7,023 | 92.3% |
| `finish` call | 0 | 0 | 0 | 90.3% |

The patterns are simple regular expressions, so these are approximate counts. The early hits are mostly not outcomes. In the first 2,000 training runs, 1,170 showed passing tests before the agent had edited a file with its editor, and 38 after an edit within the first 20 steps. The last steps do state a (claimed) result, so whole runs must not be scored as if they were neutral.

**Risk for H5-SWE.** In the same 2,000 runs only 591 had edited a file by step 20. A score on the first 20 steps mostly sees reading and searching, before the solution exists. Whether that carries any outcome signal was not tested.

**Identical prefixes.** 61,604 distinct task-and-patch combinations, as the scout found. No two runs of a task share their first 10 or 20 steps word for word. 47 runs share their first 5. In training and validation this ties 7 of 25,460 pairs, so the bound on within-task AUROC is 0.9999 at k = 5 and 1 at k = 10 and 20.

**Trivial baselines, whole runs, training and validation repositories.** Within-task AUROC for failure: more steps 0.547 (pooled 0.653), more text 0.506 (pooled 0.610). Length is a far weaker cue than in MAADBench.

**Exit status:** 60,739 submitted, 6,003 hit the iteration limit, 252 were stopped in a loop, 36 timed out, 29 had a service error, 10 are "unknown" and 5 had a program error.

## 2. WorkBench authors' published runs

**Run groups in the file.** `revisited_2026`: 16,560 rows, 24 models by 690 tasks, all tools offered, ground truth v2. This is the only group we keep. `original_2024`: 5,520 rows, five older models, ground truth v1, some with only the relevant domains' tools. `other`: 1,380 rows, two models with only the relevant domains' tools. The last two contain 320 and 30 rows on templates that are not in our split.

**Tool results** exist: the 144 files named in `results_file` hold, per task, the calls and the text of an `AgentResult` with every call's `observation` and the final answer. The text is parsed with `ast` into a syntax tree and not evaluated. Calls and results agree in every run.

**Split** by the SHA-256 of `base_template`, through `testbed/splits.json`. Every row of the kept group maps to a template.

| | Templates | Runs |
|---|---:|---:|
| Train | 27 | 6,480 |
| Validation | 7 | 1,680 |
| Test | 35 | 8,400 |

**Test rows are confirmatory.** They are in `test_*.jsonl`; training and validation rows are in `dev_*.jsonl`. `load_workbench("test")` raises unless `confirmatory=True` and a purpose are given, and then adds a line to `results/TEST_ACCESS.md`. The SWE loaders have the same guard.

**Conversion** (`convert_workbench`). Each run becomes a routing step per domain turn, a `tool_call` step per call, and a finishing step. `*_decisions.jsonl` has one record per decision; `decision_state` returns what a router may see (task text and earlier turns with calls and results).

- *Calls outside the five domains.* 4,376 of the 26,856 development calls go to `company_directory`, and 35 have a malformed tool name. Neither is a possible routing choice, and in the live testbed every specialist holds the directory tool. Such a call joins the turn that follows it, or the last turn at the end of a run. **This departs from the literal rule** (text before the first dot), which would make `company_directory` a sixth domain that is never acceptable. The manager confirmed the departure on 2026-12-27. It removes 4,765 decision points on the development templates: 23,367 under the literal rule, 18,602 here. Of these, 3,822 were `company_directory` turns, 35 were malformed names, and 908 were turns of one domain that such calls had split.
- *Labels* follow section 5 and equal `testbed/analysis.py::_step_accuracy` with `testbed/system.py::oracle_order` on every development run.
- *Runs that ended in an error* (53) did not choose to finish and have no FINISH decision. 34 of them made no call and have no steps.
- `status` uses the testbed's rule. The live testbed cuts `content` at 4,000 characters; this file does not.

**Development templates only** (24 models, 340 tasks):

| | Count | Acceptable |
|---|---:|---:|
| Decision points | 18,602 | 86.9% |
| After the first decision | 10,476 | 92.1% |
| Choices of a domain | 10,495 | 80.9% |
| On the tasks that need an action | 15,145 | 96.4% |

72.6% of runs are correct, and 319 tasks have both outcomes. Per model, the acceptable share runs from 82.8% (`gemini-3.5-flash`) to 89.1% (`gemini-3.1-pro`); see `development_by_model`.

**Limits for H2-published**
- *Little independent data.* The 18,602 decisions are only 1,038 distinct pairs of task and route so far. The template stays the cluster.
- *Tasks that need no action.* For 66 of 340 tasks the ground truth is "do nothing", so the only acceptable first choice is FINISH. A router cannot know this before a look-up. These account for 1,579 first decisions, and explain most of the unacceptable ones.
- Otherwise the published agents are already near the ceiling (96.4%).

**Difference from the scout.** With `company_directory` as a domain we get the same 15,260 turns, but 74.0% inside the declared domains, not 70.9%. The scout's figure results when `crm` is not read as `customer_relationship_manager`.

## 3. BFCL multi-turn

Data files only: four variants, their reference calls, the function descriptions, the data folder's README and the licence. The harness was not fetched. The files hold no outcomes. `bfcl_records` reads them; nothing is converted.

**Split** by base conversation (`configs/splits/bfcl_multi_turn.json`), stratified by one against several involved classes: 80 train (54 with several classes), 19 validation (13), 101 test (68). Rounding within strata gives 19 and 101 instead of 20 and 100. All four variants of a conversation share its part.

| Base conversations | |
|---|---:|
| Conversations; all variants | 200; 800 |
| User turns; per conversation | 734; 1 to 7, mean 3.67 |
| One class; two classes | 65; 135 |
| Reference path uses two classes | 133 |
| Domain turns in reference paths | 333 (1 or 2 each) |

Conversations per class: GorillaFileSystem 50, VehicleControlAPI 50, TradingBot 50, TravelAPI 50, MessageAPI 40, TwitterAPI 39, TicketAPI 31, MathAPI 25.

**Is routing a real decision?** Only if all eight specialists are offered. Two thirds of conversations need two classes, none needs more, and no reference path returns to an earlier class. One training conversation's path uses a class that `involved_classes` does not list.

**Variants match their base.** In all three, all 200 conversations have the same number, `path` and `involved_classes` as the base conversation, and their words are closest to that conversation. Mismatches are in `initial_config`: 7 conversations in `miss_func`, 9 in `miss_param`, 6 in `long_context` (numbers in the statistics file). `miss_func` and `miss_param` have one extra user turn each.

**Shared starting states.** Conversations with an identical `initial_config` (canonical JSON) are linked and stay on one side of the split. This gives 195 linked sets, three of them with several conversations: 063 and 083 (train); 066, 070 and 074 (test); 100, 104 and 133 (test). The variant files add no link: none shares a starting state with a base conversation outside its own set. Conversations 040 and 043 have different states but the same first user message, and they lie on two sides. No two base conversations share 60% of their words.

## Not confirmed

- How Nebius selected the released runs. The card does not say.
- Whether early steps of a coding run carry outcome signal.
- Terms of the model providers for the published WorkBench outputs, and of the code quoted in the SWE runs.
