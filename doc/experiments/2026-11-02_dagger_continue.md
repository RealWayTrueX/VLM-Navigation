# Experiment: continuing the round-1 navigator on the corrections of its own mistakes (DAgger with LoRA)

English | [简体中文](2026-11-02_dagger_continue.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-11-02 (Asia/Dubai)
- Experiment IDs: `DL3-T` (LoRA training on top of the round-1 navigator), `DL3-N` (the resulting navigator alone on val-unseen) and `DL3-F` (with the final system's modules); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md), with `DL-N` and `DL-F` of the [DL record](2026-10-31_dagger_lora.md), and using the trajectories of `DL2-D` of the [DL2 record](2026-11-01_dagger_round2.md)
- Category: `comparison` (method against the previous best system)
- Review status: draft
- Background: one DAgger round with LoRA from the released checkpoint gave the final system (DL-F, SR 62.26 on val-unseen; DL-N 59.43 with the navigator alone). A second round that retrained a fresh LoRA from the released checkpoint on both rounds' data (DAgger data listed twice) was stopped by its third-a rule: 1.31 points below DL-N on third a. On 2026-11-02 the user asked to keep raising SR
- Maintenance: protocol below written before any DL3 run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: DL3-N passed its third-a rule (+1.63 points against DL-N on third a); thirds b and c running

## Question and protocol fixed in advance

**Question.** Does training the round-1 navigator further, on the expert's corrections of its own mistakes, raise SR on R2R-CE val-unseen over the round-1 navigator, alone (DL3-N against DL-N) and with the final system's modules (DL3-F against DL-F)?

**Why.** The DL2 record tested one standard variant of a second DAgger round, a fresh policy trained on the aggregate of both rounds, and it did not improve. This record tests the other common variant: the current policy is trained further on the corrections of its own rollouts. These corrections exist already: DL2-D collected them with the round-1 navigator on all 10,365 train episodes (2,438 kept trajectories). DL2 also listed the DAgger data only twice, against three times in round 1; here the mixing rule gives four.

**Data.** As in the DL and DL2 records: the R2R-CE v1-3 train episodes of the 53 houses on the cluster, with no val-seen, val-unseen or test episode. No new trajectories are collected.

### Fixed design

- **Training (DL3-T).** A new LoRA on top of the merged round-1 model (`streamvln_v1_3_dl` of the DL record, the files hashed in its `merge.json`), with DL-T's settings: rank 64, alpha 128, dropout 0.05, the language model's projections only; one epoch, AdamW, learning rate 1 × 10⁻⁴ with a cosine schedule and 3% warm-up, weight decay 0, 16 sequences per optimizer step on one H200 (gradient accumulation 8), seed 42, upstream's dataset and image augmentation. Data: DL2-D's kept trajectories (the round-1 navigator's corrected rollouts) and DL-E's expert trajectories. The DAgger part folders are listed r = min(8, max(1, n_E / n_D rounded half up)) times, the DL record's rule, with n_D counting DL2-D's segments only (6,897 against 24,537 expert segments, so r = 4); the expert parts once. One job with a 500-minute budget and a 9-hour limit, with a 1-hour follow-up link, as DL2-T.
- **Merge and smoke test.** As in the DL and DL2 records: the adapter is merged into the round-1 model's weights; the merged model runs on the first 24 episodes of the SV2-dev manifest (val-seen), where only an invalid output or a technical error other than a misalignment stops the experiment for repair.

### Tests

- **DL3-N: the continued navigator alone.** As DL2-N: the patch-v14 evaluator with every module off, M1's layout, layer-28 hidden states recorded, each third in nine parts, with the episodes that a misalignment leaves undone run again until every episode has completed or ended by misalignment once; misaligned episodes count as failures of the system whose run ended them. Third a first: if its ΔSR against DL-N (paired over third a; `scripts/compare_systems.py`) is below −1 point, the experiment stops there. Otherwise thirds b and c run, and ΔSR against DL-N and against M1 over all 1,839 episodes is reported with the look-back record's endpoints (95% bootstrap CI over episodes and over scene clusters, 2,000 resamples, seed 20261028; exact McNemar test).
- **DL3-F: the continued navigator with the final system's modules.** As DL2-F: DL-F's modules and settings (probe gate N 16, R 1, high threshold 0.9; collision recovery K 4; mirror ensemble), with the probe refitted on DL3-N's own stops by DL-F's recipe. DL3-F runs only if DL3-N passes its third-a rule. **Primary endpoint: DL3-F against DL-F over all 1,839 episodes; an improvement if the CI's lower bound is above 0 and p < 0.05.** Also reported: DL3-F against M1, and the check that the actions before DL3-F's first intervention equal DL3-N's, except where the gate's chunk cut follows a malformed chunk.
- **Final system.** DL3-F if it is an improvement over DL-F by this rule; otherwise DL-F stays the final system.
- **Expectation, stated in advance.** DL3-N against DL-N: 0 to +2 points; DL3-F against DL-F: 0 to +2 points.
- **Caveats.** This is the third training variant after the round-1 recipe and the DL2 variant, chosen after DL2's result was known; a positive primary result is therefore one of several attempts and is reported as such. The modules and the probe recipe were designed on val-unseen failures in the look-back record.

### Cost, stated in advance

About 8 GPU-hours for DL3-T and about 8 for the tests; no new DAgger collection.

## Reproducible setup

- Checkout `VLM-Navigation-dl3` (of the commit that adds this record) with its own data root `lora3`: links to the DL record's training episodes, expert trajectories and training environment, to DL2-D's trajectories (as `dagger`), and to the merged round-1 model under the name the upstream training script needs (it picks the tokenizer by 'qwen' in the path); its own adapter and merged model. The runtime root is the DL record's (`vln-runtime-lora`, a clean upstream clone at `e48f6ff`). The training code is that of the DL2 record, unchanged; the model directory (`VLN_MODEL_DIR`) is the round-1 model.
- The val-unseen tests use the patch-v14 checkout and its runtime root with the merged DL3 model as the model directory, as in the DL and DL2 records.

## Run log

| Time (2026-11-02) | Step | Record |
| --- | --- | --- |
| 08:15–08:26 | Setup: checkout `VLM-Navigation-dl3` at `5cfe18e` with data root `lora3` (links to the DL record's episodes, expert trajectories and training environment, to DL2-D's trajectories as `dagger`, and to the merged round-1 model as the training base). DL3-T started at 08:23 on one H200 (job 1525138, 500-minute budget, 9-hour limit, follow-up link 1525139). Start report: step 0, LoRA B norm 0, the vision tower and projector equal to the round-1 model's (425 tensors, difference 0). Mix as computed: 2,438 DL2-D trajectories (6,897 segments) listed four times and 10,365 expert trajectories (24,537 segments), 52,125 segments, 3,257 optimizer steps at 8.5 s, so about 7.7 hours. Queued behind it as in the DL2 record: a gate job that passes only with the merged model, the smoke test (`dl3s_seen24`) and DL3-N third a in nine parts (`dl3n_m1_a_r0_p1`–`p9`; file preflight passed); the remaining steps run as a chain under `nohup` on the login node (`dl3_chain.sh`, the DL2 chain with the DL3 names), which stops at the first unexpected state or at the third-a rule | jobs 1525138–1525150 |
| 08:26–19:53 | DL3-T complete at 16:14 (3,257 of 3,257 steps in 470 minutes, about 7.9 GPU-hours, within its 500-minute budget): the training loss, averaged over 500 steps, fell from 0.046 (steps 1–500) to 0.006 (steps 3,001–3,257; DL-T ended at 0.011, DL2-T at 0.023). The merge wrote `lora3/models/streamvln_v1_3_dl` (392 LoRA tensors). The gate found the merged model at 16:14 and cancelled the follow-up link. Smoke test (16:14–16:21, 24 val-seen episodes): all 24 completed, with no invalid output and no technical error, so the experiment goes on (its SR is not used). DL3-N third a (ended 17:00): the nine parts completed all 613 episodes; none ended by misalignment (DL-N: 5 on this third), with no other technical error and no invalid output. Third-a rule against DL-N (`compare_systems.py`, `dl3n_vs_dln_a.json`; DL-N's 5 misaligned episodes as failures): SR 59.87 (DL-N) → 61.50 (DL3-N), ΔSR +1.63 [−2.12, +5.22] (scene clusters [−2.91, +6.01]), 73 episodes gained and 63 lost, exact McNemar p = 0.44, ΔSPL +0.89 [−2.47, +3.94]. ΔSR is not below −1 point, so thirds b and c run, as fixed in advance. Against M1 on third a (`dl3n_vs_m1_a.json`): 57.42 → 61.50, ΔSR +4.08 [−0.33, +8.32] (scene clusters [+0.87, +7.80]), 98 gained and 73 lost, p = 0.066, ΔSPL +2.02. Thirds b and c, first pass (submitted 17:00, ended 19:51): in third b 601 episodes completed, 1 ended by misalignment and 11 were left undone behind it, with no other technical error and no invalid output; the chain re-runs them as fixed | jobs 1525138–1525150, 1526221–1526231 and following, 1529321–1529323 |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
