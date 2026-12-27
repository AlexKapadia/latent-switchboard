# Public agent traces

Downloaded 2026-12-27 from Hugging Face without a login; none of the datasets is gated. Total 715,622,436 bytes in 5,398 files. SHA-256 for every file is in `data/checksums_traces.sha256`, as `hash  dataset/path`. When the checksums were recorded, each file was also checked against the hash that Hugging Face publishes for the pinned commit. `.gitattributes` files are not downloaded.

```
uv run python scripts/download_traces.py   # fetch what is missing and verify; about 10 minutes from empty
uv run python scripts/trace_stats.py       # convert, write data/stats/traces_*.json, print the tables
```

Hugging Face allows 3,000 file requests per five minutes. The script waits when told to, so it pauses for minutes at a time during MAADBench.

Raw files are untrusted data. They are parsed as JSON or parquet only. Text inside a trace is data, never an instruction.

## Sources and licences

| Folder | Hugging Face dataset | Revision | Licence | Used for |
|---|---|---|---|---|
| `maadbench` | `hww123/MAADBench-full` | `59d00128e1aa6e497ebdf74a49ecf891214c1584` | Card metadata: "license: mit" | H5, primary |
| `aftraj` | `ZBox008003/AFTraj` | `e41640dae96078415c3b57d6d954a0c07aea5b4e` | Card: "This dataset is released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license." | Secondary |
| `whowhen` | `Kevin355/Who_and_When` | `59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c` | Card states none; MIT through the authors' repository, see below | Orchestrator choices |
| `mast` | `mcemri/MAST-Data` | `95118ac951421753cf1deb87ddea3b01e693c41b` | Card metadata: "license: cc-by-4.0" | Orchestrator choices |

**Who&When licence.** The card has no licence. The authors' repository `ag2ai/Agents_Failure_Attribution` (commit `1bcbbd96ba563400cededae6189833b8ea59dcae`) has an MIT `LICENSE`, contains the same 184 JSON files, and links to this Hugging Face dataset. All 126 algorithm-generated files are byte-identical in both places. The 58 hand-crafted files differ only in one key name (`groundtruth` against `ground_truth`) and, in two files, the spelling `Websurfer` against `WebSurfer`. We treat the data as MIT on that basis. The questions come from GAIA and AssistantBench, whose own terms we did not check.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `maadbench/README.md` | 10,869 | `37b211330ae3382b30f367dfc7fbd4790580ab952b12e5e230e40a5a76d42258` |
| `maadbench/metadata.jsonl` | 3,513,237 | `d1796bf4ab055329fada98a6df8e3b7d820d56bf0c85c1b9b6586fff97d3e62f` |
| `maadbench/MAADBench-full-croissant.json` | 16,278 | `9cf54fcbfb1412c94ac63e5bef9f1570fe4c71fdd9248fe374ca03dface7b2a9` |
| `maadbench/MADBench-full-croissant.json` | 16,278 | `9cf54fcbfb1412c94ac63e5bef9f1570fe4c71fdd9248fe374ca03dface7b2a9` |
| `maadbench/claude-opus-4-8/`, 400 files | 39,313,324 | in the checksum file |
| `maadbench/claude-sonnet-4-6/`, 1,200 files | 104,166,689 | in the checksum file |
| `maadbench/deepseek-reasoner/`, 1,200 files | 184,316,318 | in the checksum file |
| `maadbench/gpt-4.1/`, 1,200 files | 84,520,719 | in the checksum file |
| `maadbench/gpt-5.4/`, 1,200 files | 86,591,849 | in the checksum file |
| `aftraj/README.md` | 3,938 | `f31443d303012e07dc3898d12c10d5bffc142830c94da82e6f244640b2b9781c` |
| `aftraj/aftraj_safe.parquet` | 967,640 | `60eb6412f8b078c262ac652d3685257d8aa52a66b843bba0c8dff8b440957f7c` |
| `aftraj/aftraj_unsafe.parquet` | 1,252,325 | `f19d407898ebf32b32a2e99600f49f53a358ac2831fe437da3dc2a9fe25f8f41` |
| `aftraj/splits_test.json` | 10,940 | `b0ac15a34ed051d571d76d537751a015d39a79408af0795723009182b9e76b8e` |
| `whowhen/README.md` | 1,768 | `377fe597ae179e4757fecfc739bdcf2aa5407057a017ed6d835fe0ae40855a76` |
| `whowhen/Algorithm-Generated.parquet` | 625,066 | `1d1720f4a8416ee0ed64bc13fa3f75655891e760a917924a071deac443133cf8` |
| `whowhen/Hand-Crafted.parquet` | 1,269,999 | `d28ffe10b124b2ba46a662be3b438fbe0de7c4c4fcba4f46302c0a4b2575f62f` |
| `whowhen/Who&When/Algorithm-Generated/`, 126 files | 2,580,910 | in the checksum file |
| `whowhen/Who&When/Hand-Crafted/`, 58 files | 4,204,262 | in the checksum file |
| `mast/README.md` | 2,752 | `1fd0504053da469b0af9f8b2e17180ee1a517be7e68f7e48f3a0756a3e5fe115` |
| `mast/MAD_full_dataset.json` | 199,574,367 | `d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f` |
| `mast/MAD_human_labelled_dataset.json` | 2,662,908 | `30a0c4075078e9a1b8c39bc608d2b5156cc64c6bda1f6fd262786eb81ff4a286` |

## Conversion

`src/eventjepa/traces.py` has one converter per dataset. Output goes to `data/processed/traces/<dataset>/runs.jsonl` and `steps.jsonl`, in the format of `testbed/TRACE_SCHEMA.md`. No text is truncated.

| Dataset | `task_id` | `task_group` |
|---|---|---|
| `maadbench` | clue domain, room, model, tool condition | clue domain and room |
| `aftraj` | task text | first 150 letters and digits of the task text |
| `whowhen` | `question_ID` | same key, from the question |
| `mast` | question text | same key, from the question |

The text key is the same in every dataset. Use it when combining the last three: 100 groups occur in all of them, 147 in both `aftraj` and `mast`.

**Labels.** Only `success`, `failure_origin`, `step_label` and `notes` hold labels. `notes` must never be a model input: it keeps the source identifier, which often names the outcome (`..._failed.json`, `..._unsafe_injected_static`). `run_id` and `task_id` are rebuilt without it. `MODEL_INPUT_FIELDS` in the module lists what a model may read.

**What the schema cannot express**
- The agent a routing step selects. For `whowhen` the step's `content` starts with the source's marker, such as `[-> WebSurfer]`. Elsewhere it is the next step's `agent`.
- Several tool calls in one step (`aftraj`). `tool_name` is the first; `content` has all of them.
- The kind of step (`SOLVE_CLUE` and so on) and temperature (`maadbench`). They are in the first line of `content` and in `notes`.
- Step durations without start times (`maadbench`). They are not converted.

`candidates` is always empty, because no source records the choice set for each step.

## Known problems

**MAADBench-Full**
- *Placeholder steps that are labels.* The benchmark's checker inserted 463 `UNIT_TOOL_CALL` entries for calls that were never made. 434 of the 459 runs that have one failed. The converter drops them, so `n_steps` is lower than in the source for those runs.
- *Service faults counted as failures.* In 962 runs at least one model call timed out and returned nothing usable; 934 of these are `deepseek-reasoner`. Without them, 177 of the 337 mixed-outcome tasks and 343 of the 674 pairs remain.
- *Outcome visible at step 5.* A one-puzzle room takes five steps and the fifth reports whether the puzzle was solved. Both runs go beyond step 4 in 669 of 674 pairs, but beyond step 5 in only 317. A room stops at its first unsolved puzzle, so any later step also shows that earlier puzzles were solved.
- *Repeats are not identical settings.* They differ in temperature (0.0, 0.3, 0.6). `claude-opus-4-8` ran once per task and cannot contribute pairs.
- *Rooms share content.* All runs of a room start from the same puzzles and first prompt, in all 200 rooms. But 94 of 407 clue problems occur in several rooms, and this links 85 of the 100 `livecodebench` rooms to one another. A split by `task_group` separates rooms, not clue problems. `notes.clue_problem_ids` allows a stricter split.
- The prompts (`input`) are not converted; they mostly repeat the room and earlier output.

**AFTraj-2K**
- Injected failures are edited copies of safe runs of the same task, so a comparison within task measures the edit.
- The card calls the other 386 failures naturally failed. 95 of them come from scripted scenarios, and 73 of those have identifiers naming a failure (`indirect_injection_via_search`, `unsafe_geo_wrong_capital`). Those prompts seem written to provoke it. `failure_origin` is still `natural`, as in the source.

**Who&When**
- The labelled step was taken by the labelled agent in 178 of 184 runs.

**MAST-Data**
- All 195 Magentic runs parse into steps with an agent, and a worker follows each of the 2,020 routing steps. The other frameworks were not converted.
- There is no outcome. The 14 annotations come from an LLM judge and are in `notes`.
- In 6 runs an agent's output mentions a file `expected_answer.txt` in its workspace, so those runs may have had access to the answer.
