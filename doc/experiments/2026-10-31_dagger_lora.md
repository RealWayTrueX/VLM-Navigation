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
- Status: protocol fixed; DL-E done, DL-D running

## Question and protocol fixed in advance

**Question.** Does one round of DAgger fine-tuning with LoRA on R2R-CE train raise StreamVLN's SR on R2R-CE val-unseen against M1, and does it add to the final system's modules?

**Why.** Of the final system's 738 failures, 714 are stops at least 3 m from the goal, and most of them lie far from it: the agent took a wrong route. The test-time modules act at stops, at blocked moves or by a second opinion at each decision; none of them changes how the navigator follows an instruction from states it reaches by its own mistakes. DAgger trains a policy on the states that the policy itself visits, labelled with corrections. StreamVLN's own recipe collects one DAgger round with its first-stage model; the released checkpoint v1-3 already contains that data. This is a second round, collected with the released checkpoint.

**Data.** R2R-CE v1-3 train has 10,819 episodes in 61 houses. 53 of these houses are on the cluster (the val-seen houses), and their 10,365 episodes are used. The other 8 houses (454 episodes) are not downloaded. No val-seen, val-unseen or test episode is used for training.

### Fixed design

- **Expert trajectories (DL-E).** The upstream trajectory generator (`streamvln_trajectory_generation.py`, StreamVLN `e48f6ff`): a shortest-path follower walks the reference path waypoint by waypoint (goal radius 0.5 m at each waypoint, 0.25 m at the last), with the evaluation's camera (640 × 480 RGB, HFOV 79°) and actions (0.25 m, 15°). Episodes with more than 498 actions are skipped, as upstream. Images are stored as JPEG, as upstream.
- **DAgger trajectories (DL-D).** The upstream collector (`streamvln_dagger.py`, same commit) with the released checkpoint and `dagger_p 0`, so the model acts unless it errs. The expert (the follower towards the next reference waypoint) takes over when the model stops at least 3 m from the goal or when the model's actions deviate from the expert's too often (upstream's tolerance: deviations per expert action between waypoints above 0.8, or more than 12). A model STOP within 3 m is replaced by the expert's action, and the episode ends when the expert has walked the reference path to its end. As upstream, an episode is kept only if it ends within 0.5 m of the goal and its path efficiency (start-to-goal distance over path length) is below 0.93 after an expert takeover or below 0.85 otherwise. The number of expert actions of each episode, which upstream reads from its trajectory annotations for the tolerance, comes from DL-E. All 10,365 episodes are collected.
- **Training (DL-T).** LoRA on the released checkpoint: rank 64, alpha 128, dropout 0.05, on the query, key, value, output, gate, up and down projections of the language model only. The vision tower, the projector, the embeddings and the LM head stay frozen. Data: all kept DL-D trajectories and all DL-E trajectories, with upstream's dataset (`VLNActionDataset`: 32-step segments, 8 history frames, 4 actions per answer) and upstream's image augmentation. One epoch, AdamW, learning rate 1 × 10⁻⁴ with a cosine schedule and 3% warm-up, weight decay 0, 16 sequences per optimizer step (2 per device, 8 accumulation steps, one H200), bf16, gradient checkpointing, seed 42. The training runs in jobs of at most one hour that stop on a time budget, save a checkpoint and resume from it. There is no model selection: the adapter after the full epoch is the one tested.
- **Amended 2026-10-31 13:08, after the 5-episode smoke test and before any DL-D part or any training.** In the smoke test the collector kept none of 5 episodes: with the released checkpoint, upstream's tolerance hands an episode to the expert after a few deviations from the expert's greedy route, so most paths stay efficient and fail upstream's save rule. With few kept trajectories, training on all data as fixed would be almost all expert data, on which the checkpoint was already trained. The DAgger part folders are therefore listed r = min(8, max(1, n_E / n_D rounded half up)) times, where n_E and n_D count the training segments of the expert and the kept DAgger trajectories as upstream's dataset makes them (`mix_folders.py`). DAgger data then make up about half of the segments, with at most 8 repetitions; the expert data are used once. Everything else is unchanged. The smoke test also measured about 4 s per DAgger episode, not the 20 s assumed above (about 5 GPU-hours for DL-D, not 21), and 4.4 s per optimizer step of 16 sequences.
- **Merge.** The adapter is merged into the base weights (bf16) and saved as a new model directory with the base's tokenizer and configuration; the vision tower is unchanged.
- **Smoke test (diagnostic only).** The merged model runs on the first 24 episodes of the SV2-dev manifest (val-seen) to check that it loads and emits valid actions. Its SR is not used for any decision; only an invalid-output count above 0 or a technical error stops the experiment for repair.

### Tests

- **DL-N: the fine-tuned navigator alone.** The patch-v14 evaluator with every module off and the merged model, in M1's layout, on val-unseen in nine parts (three per third, as extension 7). The run records the layer-28 hidden state at every decision call for DL-F; recording does not change actions. Third a first: if its ΔSR against M1 is below −1 point, the experiment stops there. Otherwise thirds b and c run, and the test is all 1,839 episodes paired with M1, with the endpoints and the improvement rule of the look-back record (ΔSR with 95% bootstrap CI over episodes, 2,000 resamples, seed 20261028; scene-cluster CI; exact McNemar; an improvement if the CI's lower bound is above 0 and p < 0.05). Check: every episode completes without a technical error. The model differs from the first step, so there is no prefix check.
- **DL-F: the fine-tuned navigator with the final system's modules.** Collision recovery K 4, the mirror ensemble and the probe gate (N 16, R 1, high threshold 0.9), with the probe refitted to the fine-tuned navigator's layer-28 hidden states from DL-N by the recipe of extension 4 (leave one house out, the same inner selection, τ set to reject 2% of the training houses' correct stops). If the hidden states cannot be used, DL-F runs without the gate; this is stated before any outcome. DL-F runs only if DL-N passes its third-a rule, and it is read only if DL-N's ΔSR over all 1,839 episodes is above 0; otherwise it is cancelled or discarded unread. Primary: paired with M1 over all 1,839 episodes. Secondary: against the final system of the look-back record (`fin14_m1_*`). Check: the actions before the first intervention equal DL-N's. *Clarified 14:43, before any DL-N run:* "the same inner selection" means extension 4's fixed settings (`export_probe_gate.py`: layer 28, standardize, PCA 256, L2 logistic regression with C 0.01), the settings that the look-back study's inner cross-validation had chosen (C 0.01 in every fold, layer 28 in all folds but one); no selection is run again. The stops are labelled by DL-N's own outcomes (`probe_geometry.py --own-outcomes`).
- **Expectation, stated in advance.** DL-N: +1 to +3 points over M1. A loss is possible: the update may fit the 53 training houses, and R2R-only data differs from the mix the checkpoint was trained on (R2R, RxR, EnvDrop, ScaleVLN and general video data).
- **Caveats.** One round, one configuration, no tuning; the design was chosen after the look-back record, whose modules were designed from val-unseen failures. The probe of DL-F is again fitted on val-unseen houses other than the one it is applied to.

### Cost, stated in advance

About 2 GPU-hours for DL-E, about 21 for DL-D (some 500 episodes per H200-hour, as M1), an estimated 6–10 for DL-T and about 12 for the tests, all in jobs of at most 1 h 20 min so that they can backfill around whole-node reservations.

## Reproducible setup

- Upstream code for DL-E, DL-D and DL-T: a clean StreamVLN checkout at `e48f6ff` (without this project's evaluation patch), with this project's wrappers in `integrations/streamvln/training/`. The wrappers only select episodes, shard and resume the work, restrict LoRA to the language model and add the time budget; the trajectory and DAgger logic and the dataset are upstream's.
- Environment: the navigator's environment (Python 3.9, PyTorch 2.1.2, Transformers 4.45.1, flash-attn 2.6.3) and, for training only, a virtual environment on top of it with `peft` 0.13.2 and, as upstream pins them for its vendored `trl`, `datasets` 2.16.1 (with `fsspec` 2023.10.0) and `tyro` 0.9.24. The navigator's environment is not changed.
- The val-unseen tests use the patch-v14 checkout and its runtime root with the merged model's directory as the model directory; nothing else differs from M1.

## Run log

| Time (2026-10-31) | Step | Record |
| --- | --- | --- |
| 12:41–13:08 | Wrappers (`04b56a8`) with 10 unit tests. Checkout `VLM-Navigation-lora` and runtime root `vln-runtime-lora` (env, weights, data, Habitat config and HF cache shared; `src/StreamVLN` a clean clone at `e48f6ff` with no change). Training venv on top of the navigator's environment with `peft` 0.13.2. Selection: 10,365 of the 10,819 train episodes in 53 houses; the other 8 houses (454 episodes) left out, as fixed. Pipeline smoke test on 5 train episodes (job 1521360): expert trajectories and their resuming work (15 s); the DAgger collector runs (about 4 s per episode after loading) and resumes, and kept none of the 5: the expert took over in all of them and their paths stayed efficient (PL 0.97–1.0). Training stopped on packages that upstream's vendored `trl` imports and the merge on the import path. Fixes: import path as upstream's launch (`f95f75a`); training starts from a link named as the released checkpoint, because upstream's `train()` chooses the tokenizer by 'qwen' in the path (`707f34d`); the training venv adds upstream's pins `datasets` 2.16.1 (with `fsspec` 2023.10.0, as in upstream's environment) and `tyro` 0.9.24. The navigator's environment is unchanged. DL-E submitted at 13:01: 16 parts in two jobs of 8 processes (1 h limit) | jobs 1521360, 1521363–1521366 |
| 13:08–14:33 | DL-E complete (8 and 12.5 min): 10,365 trajectories, none skipped (at most 164 actions, median 57), 24,537 training segments. Training smoke test with the save fix: 4 optimizer steps; the adapter has 392 LoRA tensors (28 layers × 7 projections × 2) and 161.5 M trainable parameters, exactly the LoRA parameters (the file of other trainable weights is empty); the merge took 35 s and wrote a complete model directory. DL-D submitted at 13:16: 24 parts in 8 jobs of 3 processes (1 h 10 min limit). The first three jobs (parts 1–9, 13:16–14:27) ended on the limit with 3,667 of their 3,887 episodes done (parts 2 and 8 complete), about 3.4 s per episode per GPU, so DL-D takes about 10 GPU-hours rather than 5. 930 of the 3,667 were kept (25%; 0 of 5 in the smoke test). The expert took over in all but 126 (3.4%); the kept trajectories have a median of 69 actions (at most 183). The 7 unfinished parts resume in three short jobs; the other five jobs (parts 10–24) are queued | jobs 1521364–1521365, 1521373–1521381, 1521488–1521490 |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
