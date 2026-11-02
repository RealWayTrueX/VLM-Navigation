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
- Status: complete. DL3-N is 1.52 points above DL-N (not significant); DL3-F is not an improvement on DL-F (−0.44 points); DL-F stays the final system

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
| 19:53–21:42 | Thirds b and c complete by re-runs at 19:57: over all of val-unseen 1,836 episodes completed and 3 ended by misalignment (DL-N: 10), with no other technical error and no invalid output. DL3-N against DL-N (`dl3n_vs_dln_abc.json`): SR 59.43 → 60.96, ΔSR +1.52 [−0.65, +3.64] (scene clusters [−1.26, +3.98]), 218 gained and 190 lost, p = 0.18. Against M1 (`dl3n_vs_m1_abc.json`): +4.57 [+2.12, +7.01] (scene clusters [+1.63, +7.25]), 286 gained and 202 lost, p = 0.00017. Probe refit: geometry at 19:58 (43,451 decision rows of 1,836 episodes), export done at 20:01 (held-out stop AUROC 0.43–0.74 per house, 114 wrong and 32 correct stops below τ). The chain stopped at 20:02 on a false alarm: `sacct` returned no state for the finished export job, although the probe file was in place. Its remaining steps ran unchanged as `dl3_chain2.sh` from 20:04. DL3-F (20:04–21:39): nine parts, all 1,839 episodes completed, with no misalignment, no technical error and no invalid output. Primary, DL3-F against DL-F (`dl3f_vs_dlf_abc.json`): SR 62.26 → 61.83, ΔSR −0.44 [−2.72, +1.63] (scene clusters [−2.34, +1.94]), 214 gained and 222 lost, p = 0.74: not an improvement, so DL-F stays the final system, as fixed in advance. Against M1: +5.44 [+2.88, +7.61], p = 1.1 × 10⁻⁵. Check against DL3-N over the 1,836 episodes it completed: the actions before the first intervention are equal in all of them | jobs 1526221–1526231 and following, 1529321–1529323, 1529409–1529411, 1529581, 1529587–1529595 |

## Results

All 1,839 val-unseen episodes; episodes ended by misalignment count as failures (DL-N 10, DL3-N 3, DL-F and DL3-F 0).

| System | SR | SPL | OSR | Step limit |
| --- | --- | --- | --- | --- |
| M1 | 56.39 | 50.14 | 63.84 | 88 |
| DL-N | 59.43 | 51.97 | 67.10 | 79 |
| DL3-N | 60.96 | 52.83 | 69.33 | 78 |
| DL-F (final system) | 62.26 | 53.08 | 71.18 | 28 |
| DL3-F | 61.83 | 53.37 | 72.00 | 35 |

| Comparison | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL [95% CI] |
| --- | --- | --- | --- | --- | --- |
| DL3-N against DL-N | +1.52 [−0.65, +3.64] | [−1.26, +3.98] | 218 / 190 | 0.18 | +0.86 [−1.04, +2.67] |
| DL3-N against M1 | +4.57 [+2.12, +7.01] | [+1.63, +7.25] | 286 / 202 | 0.00017 | +2.70 [+0.73, +4.73] |
| **DL3-F against DL-F (primary)** | −0.44 [−2.72, +1.63] | [−2.34, +1.94] | 214 / 222 | 0.74 | +0.29 [−1.52, +2.10] |
| DL3-F against M1 | +5.44 [+2.88, +7.61] | [+2.58, +8.60] | 304 / 204 | 1.1 × 10⁻⁵ | +3.23 [+1.18, +5.27] |
| DL3-F against DL3-N (1,836 episodes) | +0.76 [−1.14, +2.61] | [−0.51, +2.01] | 158 / 144 | 0.45 | |

In DL3-F the gate rejected 151 stops: of the 114 wrong ones 16 then succeeded, and of the 37 correct ones 19 then failed. Collision recovery acted in 140 episodes (998 escapes). A mirrored reply was executed at 4,396 of 41,873 calls, in 1,407 episodes.

## Evidence, conclusions and limitations

- **Conclusion.** Training the round-1 navigator further on the corrections of its own rollouts gives a navigator 1.52 points above round 1 and 4.57 above M1, so continuing works better than DL2's fresh retraining. With the modules it does not improve on DL-F (−0.44 points), so by the rule fixed in advance the final system stays DL-F.
- **The modules add less to a stronger navigator.** They add 3.48 points to M1, 2.52 to DL-N and 0.76 to DL3-N. On DL3-N the gate breaks about even (16 rejected wrong stops turned into successes, 19 rejected correct stops into failures), and so does the recovery (26 episodes gained, 29 lost). This suggests that fine-tuning repairs much of what the modules repair, and that the modules should not be expected to add much to a stronger navigator; it was not tested on another model.
- **Evidence.** Paired tests over all 1,839 episodes with the protocol's bootstrap and test. Against DL-N and DL-F the intervals include 0, so a small gain or loss is not excluded in either direction.
- **Limitations.** One training run and one seed. This is one of several training variants, chosen after DL2's result. The probe was refitted on val-unseen houses other than the one it is used in, and the modules were designed on val-unseen failures. DL3-F's probe separates this navigator's stops less well (held-out AUROC 0.43–0.74 per house).
