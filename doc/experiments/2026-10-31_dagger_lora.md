# Experiment: one round of DAgger fine-tuning of StreamVLN with LoRA

English | [简体中文](2026-10-31_dagger_lora.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-10-31 (Asia/Dubai)
- Experiment IDs: `DL-E` (expert trajectories), `DL-D` (DAgger trajectories), `DL-T` (LoRA training), `DL-N` (the fine-tuned navigator on val-unseen) and `DL-F` (the fine-tuned navigator with the final system's modules); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md)
- Category: `comparison` (method against the baseline)
- Review status: draft
- Background: the final system of the [look-back record](2026-10-29_lookback_stopping.md) (probe gate, collision recovery, mirror ensemble) raised SR on val-unseen from 56.39 to 59.87. On 2026-10-31 the user approved light training of the navigator to go further
- Maintenance: protocol below written before any DL run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: protocol fixed; nothing run yet

## Question and protocol fixed in advance

**Question.** Does one round of DAgger fine-tuning with LoRA on R2R-CE train raise StreamVLN's SR on R2R-CE val-unseen against M1, and does it add to the final system's modules?

**Why.** Of the final system's 738 failures, 714 are stops at least 3 m from the goal, and most of them lie far from it: the agent took a wrong route. The test-time modules act at stops, at blocked moves or by a second opinion at each decision; none of them changes how the navigator follows an instruction from states it reaches by its own mistakes. DAgger trains a policy on the states that the policy itself visits, labelled with corrections. StreamVLN's own recipe collects one DAgger round with its first-stage model; the released checkpoint v1-3 already contains that data. This is a second round, collected with the released checkpoint.

**Data.** R2R-CE v1-3 train has 10,819 episodes in 61 houses. 53 of these houses are on the cluster (the val-seen houses), and their 10,365 episodes are used. The other 8 houses (454 episodes) are not downloaded. No val-seen, val-unseen or test episode is used for training.

### Fixed design

- **Expert trajectories (DL-E).** The upstream trajectory generator (`streamvln_trajectory_generation.py`, StreamVLN `e48f6ff`): a shortest-path follower walks the reference path waypoint by waypoint (goal radius 0.5 m at each waypoint, 0.25 m at the last), with the evaluation's camera (640 × 480 RGB, HFOV 79°) and actions (0.25 m, 15°). Episodes with more than 498 actions are skipped, as upstream. Images are stored as JPEG, as upstream.
- **DAgger trajectories (DL-D).** The upstream collector (`streamvln_dagger.py`, same commit) with the released checkpoint and `dagger_p 0`, so the model acts unless it errs. The expert (the follower towards the next reference waypoint) takes over when the model stops at least 3 m from the goal or when the model's actions deviate from the expert's too often (upstream's tolerance: deviations per expert action between waypoints above 0.8, or more than 12). A model STOP within 3 m is replaced by the expert's action, and the episode ends when the expert has walked the reference path to its end. As upstream, an episode is kept only if it ends within 0.5 m of the goal and its path efficiency (start-to-goal distance over path length) is below 0.93 after an expert takeover or below 0.85 otherwise. The number of expert actions of each episode, which upstream reads from its trajectory annotations for the tolerance, comes from DL-E. All 10,365 episodes are collected.
- **Training (DL-T).** LoRA on the released checkpoint: rank 64, alpha 128, dropout 0.05, on the query, key, value, output, gate, up and down projections of the language model only. The vision tower, the projector, the embeddings and the LM head stay frozen. Data: all kept DL-D trajectories and all DL-E trajectories, with upstream's dataset (`VLNActionDataset`: 32-step segments, 8 history frames, 4 actions per answer) and upstream's image augmentation. One epoch, AdamW, learning rate 1 × 10⁻⁴ with a cosine schedule and 3% warm-up, weight decay 0, 16 sequences per optimizer step (2 per device, 8 accumulation steps, one H200), bf16, gradient checkpointing, seed 42. The training runs in jobs of at most one hour that stop on a time budget, save a checkpoint and resume from it. There is no model selection: the adapter after the full epoch is the one tested.
- **Merge.** The adapter is merged into the base weights (bf16) and saved as a new model directory with the base's tokenizer and configuration; the vision tower is unchanged.
- **Smoke test (diagnostic only).** The merged model runs on the first 24 episodes of the SV2-dev manifest (val-seen) to check that it loads and emits valid actions. Its SR is not used for any decision; only an invalid-output count above 0 or a technical error stops the experiment for repair.

### Tests

- **DL-N: the fine-tuned navigator alone.** The patch-v14 evaluator with every module off and the merged model, in M1's layout, on val-unseen in nine parts (three per third, as extension 7). The run records the layer-28 hidden state at every decision call for DL-F; recording does not change actions. Third a first: if its ΔSR against M1 is below −1 point, the experiment stops there. Otherwise thirds b and c run, and the test is all 1,839 episodes paired with M1, with the endpoints and the improvement rule of the look-back record (ΔSR with 95% bootstrap CI over episodes, 2,000 resamples, seed 20261028; scene-cluster CI; exact McNemar; an improvement if the CI's lower bound is above 0 and p < 0.05). Check: every episode completes without a technical error. The model differs from the first step, so there is no prefix check.
- **DL-F: the fine-tuned navigator with the final system's modules.** Collision recovery K 4, the mirror ensemble and the probe gate (N 16, R 1, high threshold 0.9), with the probe refitted to the fine-tuned navigator's layer-28 hidden states from DL-N by the recipe of extension 4 (leave one house out, the same inner selection, τ set to reject 2% of the training houses' correct stops). If the hidden states cannot be used, DL-F runs without the gate; this is stated before any outcome. DL-F runs only if DL-N passes its third-a rule, and it is read only if DL-N's ΔSR over all 1,839 episodes is above 0; otherwise it is cancelled or discarded unread. Primary: paired with M1 over all 1,839 episodes. Secondary: against the final system of the look-back record (`fin14_m1_*`). Check: the actions before the first intervention equal DL-N's.
- **Expectation, stated in advance.** DL-N: +1 to +3 points over M1. A loss is possible: the update may fit the 53 training houses, and R2R-only data differs from the mix the checkpoint was trained on (R2R, RxR, EnvDrop, ScaleVLN and general video data).
- **Caveats.** One round, one configuration, no tuning; the design was chosen after the look-back record, whose modules were designed from val-unseen failures. The probe of DL-F is again fitted on val-unseen houses other than the one it is applied to.

### Cost, stated in advance

About 2 GPU-hours for DL-E, about 21 for DL-D (some 500 episodes per H200-hour, as M1), an estimated 6–10 for DL-T and about 12 for the tests, all in jobs of at most 1 h 20 min so that they can backfill around whole-node reservations.

## Reproducible setup

- Upstream code for DL-E, DL-D and DL-T: a clean StreamVLN checkout at `e48f6ff` (without this project's evaluation patch), with this project's wrappers in `integrations/streamvln/training/`. The wrappers only select episodes, shard and resume the work, restrict LoRA to the language model and add the time budget; the trajectory and DAgger logic and the dataset are upstream's.
- Environment: the navigator's environment (Python 3.9, PyTorch 2.1.2, Transformers 4.45.1, flash-attn 2.6.3) and, for training only, a virtual environment on top of it with `peft` 0.13.2. The navigator's environment is not changed.
- The val-unseen tests use the patch-v14 checkout and its runtime root with the merged model's directory as the model directory; nothing else differs from M1.

## Run log

| Time (2026-10-31) | Step | Record |
| --- | --- | --- |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
