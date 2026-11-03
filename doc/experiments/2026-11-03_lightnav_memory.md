# Experiment: the memory ladder on a second navigator (LightNav-0), for the CVPR memory study

English | [简体中文](2026-11-03_lightnav_memory.zh-CN.md)

## Identity and status

- Author: fangming (protocol and code: Claude; cluster runs: a collaborator under his own accounts and in a runtime he builds from public sources, following [the runbook](../cvpr_memory_runbook.md))
- Date: from 2026-11-03 (Asia/Dubai)
- Experiment IDs: `LM-S` (smoke test, 10 episodes per condition), `LM-ST` (`standard`, LightNav-0 unchanged), `LM-N` (`nocache`, the paired baseline), `LM-R` (`removed`), `LM-C` (`current`), `LM-B` (`black`), `LM-SH` (`shuffle`), `LM-RV` (`reverse`), all on R2R-CE val-unseen; `LN-R` of the [LightNav-0 reproduction record](2026-11-02_lightnav_reproduction.md) is the reference for `LM-ST`
- Category: `diagnostic` (what a frozen navigator takes from its memory)
- Review status: draft
- Background: the CVPR 2027 draft ("What Does a Video-LLM Navigator Read from Its Memory?") rests on StreamVLN. Its full ladder on the H200 is now complete ([summary](../analysis/g1_h200_ladder.json), built by `scripts/summarize_memory_ladder.py` from the M2 and M3 runs of the [HPC record](2026-10-27_hpc_madar_streamvln.md)): deleting the memory leaves 74.9% of the episodes without STOP and SR at 12.23, while a memory block of eight copies of the current view (SR 38.44, 18.8% never stop) or of eight black frames (SR 38.44, 24.9% never stop) restores most of the stopping. The draft names a second navigator as its main missing piece. On 2026-11-03 the user chose LightNav-0, which reproduces on our cluster ([LN-R](2026-11-02_lightnav_reproduction.md)) and keeps its memory as frames
- Maintenance: protocol below written before any run of this record. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: protocol fixed; smoke test submitted

## Question and protocol fixed in advance

**Question.** Does a second video-LLM navigator, with another architecture, memory design and training, depend on its memory in the same two ways as StreamVLN: does deleting its memory mostly stop it from stopping, and is that restored by a memory that keeps the format but carries no history? Does it read the content and the order of its memory?

**How LightNav-0 holds its memory.** At every call it sees its current observation (the `current` SlowFast tier: the newest two frames at full resolution) and a memory of four further tiers that sample the episode back to its first two frames (`fast`, `mid`, `long`, `anchor`), each segment with its own `<video>` placeholder and timestamps. Unlike StreamVLN, the memory enters from the third step on, at every call.

**Conditions** (`integrations/lightnav/memory_conditions.py`; only what fills the memory changes; segment layout, frame indices and timestamps, pooling and prompt stay, except in `removed`):

| Condition | Memory | StreamVLN analogue |
| --- | --- | --- |
| `nocache` | unchanged, without LightNav-0's ViT cache | Standard |
| `removed` | memory segments dropped; the prompt holds one `<video>`, as at the first two steps of every episode | Removed |
| `current` | every memory frame replaced by the current frame | Current ×8 |
| `black` | every memory frame black | Black ×8 |
| `shuffle` | the memory's frame pairs (ViT tubelets) in a random order, seeded per episode and step | Shuffled |
| `reverse` | the memory's frames in reverse order | Reversed |

`nocache` is the baseline of every comparison: the other conditions cannot use the ViT cache, which is keyed by frame index, so the baseline runs the same code path. `standard` (LightNav-0 unchanged, with the cache) is run in the same runtime as a check: its forced-stop SR against LN-R's 67.70 shows that the runtime reproduces LN-R, and its comparison with `nocache` shows what dropping the cache changes. The conditions that need the reference path (Other route, True-route pick) are not run on LightNav-0: they would need renders with its camera.

**Setting.** The released checkpoint and evaluation of the LN-R record (repository `3015508`, checkpoint revision `826dc5f`, greedy decoding, step limit 500), with `samples_memory.patch` applied to a copy of the repository, in a runtime built from public sources by `integrations/lightnav/setup_runtime.sh` (the official R2R-CE v1-3 episodes, checked against this project's by SHA-256; the Matterport3D scenes from the runner's own licence); all 1,839 val-unseen episodes in nine shards. Scoring as in this project: an episode that reaches the step limit fails (LightNav-0's own evaluation forces STOP there and counts it a success within 3 m; that reading is kept as forced-stop SR).

**Endpoints** (`scripts/analyze_lightnav_memory.py`): per condition SR, SPL, OSR, the paired difference in SR to `nocache` with 95% bootstrap intervals over episodes and over houses (2,000 resamples, seed 20261010), the exact McNemar test; the stop endpoints of the StreamVLN study: never-stopped rate, SR among the episodes that stop, forced-stop SR, wrong stops after having been within 3 m, and episodes that were within 3 m and reached the limit; median steps.

**Predictions, stated in advance.** If LightNav-0 reads the presence of its memory as a sign of where it is in the episode, as StreamVLN appears to: `removed` raises the never-stopped rate by at least 20 points over `nocache`, and `current` and `black` keep it within 10 points of `nocache`. If its stopping rests on the current view (its prompt says it may be at the beginning, middle or end of the task, and it was trained with DAgger and reinforcement learning), `removed` costs SR through the route, with a never-stopped rate within 10 points of `nocache`. Both outcomes go into the paper. If it reads the order of its memory, `shuffle` and `reverse` lower SR (the episode interval below zero).

**Decision rules.** A condition changes SR when the episode interval excludes zero and p < 0.05; it is equivalent within ±2 points only when the whole interval lies inside. A run is repeated only after a technical failure (job ID and reason in the run log), never because of its result; no condition is added or dropped after results are seen, and no threshold changes.

**Checks.** Smoke test before the full runs: every condition completes its 10 episodes, and the client imports the patched copy (the job stops otherwise). `standard` against LN-R: forced-stop SR within 1 point of 67.70 (otherwise the runtime is checked before anything is interpreted). `nocache` against `standard` on all episodes: the share of episodes with identical outcome and length is reported; it measures what dropping the cache changes. Each condition must hold all 1,839 episodes exactly once.

**Cost, stated in advance.** LN-R took 3.27 GPU-hours with the cache. Without it, and with `removed`, `current` and `black` possibly running to the step limit more often, about 5 to 15 GPU-hours per condition; with `standard`, 35 to 95 in all.

## Reproducible setup

Code: `integrations/lightnav/` (the conditions, the patch, `slurm/memory_part.sbatch`, `setup_runtime.sh`), `scripts/analyze_lightnav_memory.py`, tests in `tests/test_lightnav_memory_conditions.py` and `tests/test_analyze_lightnav_memory.py`. The runtime is built like LN-R's (`repo`, `env_habitat`, `env_client`, `checkpoints/LightNav-0`, `data`), plus the patched copy `repo-mem`, by `setup_runtime.sh` in the runner's own folder; outputs go to a separate folder. The [runbook](../cvpr_memory_runbook.md) lists every command.

## Run log

| Time (2026-11-03) | Step | Record |
| --- | --- | --- |
| 20:40–21:02 | Setup: `repo-mem` cloned from LN-R's repository at `3015508` and patched (12 lines in `samples.py`). On the login node, with LightNav-0's own `slowfast_segments` and the checkpoint's tiers, every condition gives the expected layout at steps 1, 2, 40 and 150 (`standard` and `nocache` identical to LightNav-0's segments; the current observation never changes; `shuffle` and `reverse` only move memory content). As a check of the code only, smoke jobs were submitted under the project's account in LN-R's runtime, 10 episodes per condition (`standard` not included); they are not runs of this record. The record's runs are left to the collaborator, in a runtime of his own (decision of the user, 2026-11-03) | jobs 1547894–1547899 |
| 21:45 | The six smoke jobs of the code check were cancelled before they started: the collaborator's smoke test (runbook, step 4) covers the same code paths in his own runtime (decision of the user, 2026-11-03) | jobs 1547894–1547899 cancelled |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
