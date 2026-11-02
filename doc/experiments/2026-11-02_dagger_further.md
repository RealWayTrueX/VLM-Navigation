# Experiment: a further round on the continued navigator (DAgger with LoRA)

English | [简体中文](2026-11-02_dagger_further.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-11-02 (Asia/Dubai)
- Experiment IDs: `DL4-D` (the rollouts of the continued navigator on the train episodes), `DL4-T` (LoRA training on top of that navigator), `DL4-N` (the resulting navigator alone on val-unseen) and `DL4-F` (with the final system's modules); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md), with `DL-F` of the [DL record](2026-10-31_dagger_lora.md) and with `DL3-N` and `DL3-F` of the [DL3 record](2026-11-02_dagger_continue.md)
- Category: `comparison` (method against the previous best system)
- Review status: draft
- Background: training the round-1 navigator further on the corrections of its own rollouts (DL3) raised the navigator alone to SR 60.96 on all of val-unseen, from 59.43 for DL-N (+1.52 [−0.65, +3.64], p = 0.18) and 56.39 for M1 (+4.57 [+2.12, +7.01]). DL3-F had not run when this protocol was written, so none of its outcomes was known. On 2026-11-02 the user asked to keep raising SR
- Maintenance: protocol below written before any DL4 run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: stopped on 2026-11-03 before DL4-T by decision; no result

## Question and protocol fixed in advance

**Question.** Does one more turn of the same loop, collecting the mistakes of the current navigator and training it further on their corrections, raise SR on R2R-CE val-unseen again, alone (DL4-N against DL3-N) and with the final system's modules (DL4-F against the final system)?

**Why.** The DL3 record continued the round-1 navigator on rollouts of that same navigator. This record repeats that recipe once, with rollouts of the navigator that DL3 produced: its mistakes differ from the round-1 navigator's, so the corrections are new data. Recent work reports gains from repeated rounds of this kind (CorrectNav). The trajectories have to be collected, unlike in DL3.

**Data.** As in the DL, DL2 and DL3 records: the R2R-CE v1-3 train episodes of the 53 houses on the cluster, with no val-seen, val-unseen or test episode.

### Fixed design

- **Rollouts (DL4-D).** As DL2-D, with the merged DL3 model (`lora3/models/streamvln_v1_3_dl`) as the policy: upstream's collector on all 10,365 train episodes, 24 parts in 8 jobs of three processes, with the keep rule and the tolerance of the DL record. A part that a job leaves unfinished is submitted again; the collector resumes it.
- **Training (DL4-T).** As DL3-T: a new LoRA on top of the merged DL3 model with DL-T's settings (rank 64, alpha 128, dropout 0.05, the language model's projections only; one epoch, AdamW, learning rate 1 × 10⁻⁴ with a cosine schedule and 3% warm-up, weight decay 0, 16 sequences per optimizer step on one H200, seed 42, upstream's dataset and image augmentation). Data: DL4-D's kept trajectories and DL-E's expert trajectories. The DAgger part folders are listed r = min(8, max(1, n_E / n_D rounded half up)) times, the DL record's rule, with n_D counting DL4-D's segments only; the expert parts once. One job with a 500-minute budget and a 9-hour limit, with a 1-hour follow-up link.
- **Merge and smoke test.** As in the earlier records: the adapter is merged into the DL3 model's weights; the merged model runs on the first 24 episodes of the SV2-dev manifest (val-seen), where only an invalid output or a technical error other than a misalignment stops the experiment for repair.

### Tests

- **DL4-N: the navigator alone.** As DL3-N: the patch-v14 evaluator with every module off, M1's layout, layer-28 hidden states recorded, each third in nine parts, with the episodes that a misalignment leaves undone run again until every episode has completed or ended by misalignment once; misaligned episodes count as failures of the system whose run ended them. Third a first: if its ΔSR against DL3-N (paired over third a; `scripts/compare_systems.py`) is below −1 point, the experiment stops there. Otherwise thirds b and c run, and ΔSR against DL3-N and against M1 over all 1,839 episodes is reported with the look-back record's endpoints (95% bootstrap CI over episodes and over scene clusters, 2,000 resamples, seed 20261028; exact McNemar test).
- **DL4-F: with the final system's modules.** As DL3-F: DL-F's modules and settings (probe gate N 16, R 1, high threshold 0.9; collision recovery K 4; mirror ensemble), with the probe refitted on DL4-N's own runs by DL-F's recipe. DL4-F runs only if DL4-N passes its third-a rule. **Primary endpoint: DL4-F against the final system over all 1,839 episodes; an improvement if the CI's lower bound is above 0 and p < 0.05.** The final system here is the outcome of the DL3 record's rule: DL3-F if it improved on DL-F, otherwise DL-F. Also reported: DL4-F against DL-F, against DL3-F and against M1, and the check that the actions before DL4-F's first intervention equal DL4-N's, except where the gate's chunk cut follows a malformed chunk.
- **Final system.** DL4-F if it is an improvement by this rule; otherwise the final system stays as it is.
- **Expectation, stated in advance.** DL4-N against DL3-N: 0 to +2 points; DL4-F against the final system: 0 to +3 points.
- **Caveats.** This is the fourth training variant, chosen after DL3-N's result was known; a positive primary result is therefore one of several attempts and is reported as such. The modules and the probe recipe were designed on val-unseen failures in the look-back record, and the probe is fitted on val-unseen houses other than the one it is used in.

### Cost, stated in advance

About 11 GPU-hours for DL4-D, 8 for DL4-T and 8 for the tests.

## Reproducible setup

- Checkout `VLM-Navigation-dl4` (of the commit that adds this record) with its own data root `lora4`: links to the DL record's training episodes, expert trajectories and training environment, and to the merged DL3 model under the name the upstream training script needs (it picks the tokenizer by 'qwen' in the path); its own rollouts (`dagger`), adapter and merged model. The runtime root is the DL record's (`vln-runtime-lora`, a clean upstream clone at `e48f6ff`). The training code is that of the DL2 and DL3 records, unchanged; the model directory (`VLN_MODEL_DIR`) is the merged DL3 model for DL4-D and DL4-T.
- The val-unseen tests use the patch-v14 checkout and its runtime root with the merged DL4 model as the model directory, as in the earlier records.

## Run log

| Time (2026-11-02) | Step | Record |
| --- | --- | --- |
| 20:01–20:07 | Setup: checkout `VLM-Navigation-dl4` at `d61eaae` with data root `lora4` (links to the DL record's episodes, expert trajectories and training environment, and to the merged DL3 model as the training base). DL4-D submitted at 20:05: 24 parts in 8 jobs of three processes (1 h 40 min limit), with the merged DL3 model as the policy. Queued behind it as in the DL3 record: DL4-T on one H200 (500-minute budget, 9-hour limit) with its follow-up link, a gate job that passes only with the merged model, the smoke test (`dl4s_seen24`) and DL4-N third a in nine parts (`dl4n_m1_a_r0_p1`–`p9`; file preflight passed). The remaining steps run as a chain under `nohup` on the login node (`dl4_chain.sh`, the DL3 chain with the DL4 names and comparisons). Its checks of the gate and of the probe export rest on the files alone, because `sacct` returned no state for a finished job in the DL3 run | jobs 1529596–1529605, 1529607–1529617 |
| 2026-11-03 00:48 | Stopped by decision, with the last DL4-D job still running and before DL4-T. On 2026-11-03 the user asked not to spend experiment time on work without result value. DL3 showed that a further round of this collector adds 1.52 points to the navigator (not significant) and that the modules then add 0.76, so DL4 had no route to a useful SR; its one remaining use was as a control that would explain a difference in DL5, not raise SR. The trajectories of the finished parts stay on disk unused | jobs 1529603–1529605, 1529607–1529617 cancelled, chain ended |

## Results

None: the experiment was stopped before training.

## Evidence, conclusions and limitations

None: no navigator was trained or tested.
