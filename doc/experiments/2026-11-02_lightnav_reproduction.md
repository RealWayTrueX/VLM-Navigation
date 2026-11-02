# Experiment: reproducing LightNav-0 on our cluster

English | [简体中文](2026-11-02_lightnav_reproduction.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-11-02 (Asia/Dubai)
- Experiment ID: `LN-R` (the released LightNav-0 checkpoint with its own evaluation code on all of R2R-CE val-unseen); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md) and `DL-F` of the [DL record](2026-10-31_dagger_lora.md)
- Category: `reproduction` (of a published result, as a possible base)
- Review status: draft
- Background: on 2026-11-02 the user set the goal of publication level, read as the state of the art on R2R-CE val-unseen, and chose to run two cheap experiments before any large training. This is the second; the first is the [DL5 record](2026-11-02_dagger_relabel.md). Among the stronger navigators with public weights, LightNav-0 (arXiv 2608.30935, a single camera, Apache-2.0) reports the highest SR, 68.5. A search found no outside confirmation of that number
- Maintenance: protocol below written before any LN-R run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: protocol fixed; the nine shards are running

## Question and protocol fixed in advance

**Question.** Does the released LightNav-0 checkpoint reach its reported SR on our cluster, and is it a usable base for this project?

**Design.** The repository (`github.com/lightorigins/LightNav-0`) and the checkpoint (`huggingface.co/LightOriginsHQ/LightNav-0`) at pinned revisions, unchanged, with their own evaluation: its environment server (Python 3.9, habitat-sim 0.3.1, habitat-lab 0.3.20231024) and client (Python 3.11, vLLM backend), `habitat_server/configs/vlnce_r2r.yaml`, greedy decoding, on all 1,839 R2R val-unseen episodes on H200 GPUs, split into shards (`--split-id`, `--split-num`) so that each job fits a short slot of the queue. Only the paths to our data change.

**Differences from our evaluation, to be stated next to any comparison.** Camera 480 × 270, horizontal field of view 120°, 0.88 m above the floor (ours: 640 × 480, 79°, 1.25 m). `velocity_control` with up to 0.25 m and 30° per step, one model call per step (ours: forward 0.25 m, turns of 15°, a call about every four steps). A different simulator version, and a forced STOP at step 500.

**Endpoints.** SR, SPL, OSR and NE over all 1,839 episodes; the share of step-limit episodes; paired with M1 and DL-F per episode (95% bootstrap CI over episodes and over scene clusters, 2,000 resamples, seed 20261028; exact McNemar test), with the caveat above; the overlap of its failures with DL-F's.

**Decision rule, fixed in advance.**
- SR 66 or more: LightNav-0 is the candidate base for further work.
- SR from 62 to below 66: the released OmniNav-Flow checkpoint is tested in the same way before a base is chosen.
- SR below 62: effort goes to the project's own training route (DL5 and what follows it).

**Caveats.** Any result on this checkpoint is another team's model, so by itself it is no contribution of this project. Nothing here looks at val-unseen failures to design anything.

### Cost, stated in advance

About a day for the two environments, and 10 to 25 GPU-hours.

## Reproducible setup

Folder `lightnav` beside the other runtime roots: `repo` (the pinned clone), `env_habitat`, `env_client`, `checkpoints`, `outputs`, `logs`. The repository's code is read before it runs. Neither the repository nor the weights are copied into this repository.

## Run log

| Time (2026-11-02) | Step | Record |
| --- | --- | --- |
| 22:21–23:20 | Setup: repository at `3015508`, both environments built, checkpoint downloaded (it holds no Python files, so nothing from it is executed); only the data paths are changed. A stub ground-truth file built from the reference paths lets the evaluation start; it feeds NDTW only, so NDTW is not reported. Small test: 9 episodes ran through the whole pipeline at 4.9 s per episode, about 2.5 GPU-hours for all 1,839; 6 of the 9 succeeded, too few to mean anything. Then the nine shards were submitted (jobs of one hour). `scripts/adapt_lightnav_results.py` turns the results into this project's format, under both readings of the step limit | test job 1531920, shards 1531921–1531929 |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
