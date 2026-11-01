# Experiment: a second DAgger round of StreamVLN with LoRA, on the data of both rounds

English | [简体中文](2026-11-01_dagger_round2.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-11-01 (Asia/Dubai)
- Experiment IDs: `DL2-D` (DAgger trajectories of the round-1 navigator), `DL2-T` (LoRA training on both rounds' data), `DL2-N` (the round-2 navigator alone on val-unseen) and `DL2-F` (the round-2 navigator with the final system's modules); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md) and with `DL-N` and `DL-F` of the [DL record](2026-10-31_dagger_lora.md)
- Category: `comparison` (method against the previous best system)
- Review status: draft
- Background: in the DL record one DAgger round with LoRA raised SR on val-unseen from 56.39 (M1) to 59.43 with the navigator alone (DL-N) and to 62.26 with the look-back record's modules (DL-F). On 2026-11-01 the user asked to raise SR further and to update the course report
- Maintenance: protocol below written before any DL2 run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: protocol fixed; DL2-D and DL2-T done; DL2-N running

## Question and protocol fixed in advance

**Question.** Does a second DAgger round raise SR on R2R-CE val-unseen over the first: trajectories collected by the round-1 navigator, and a new LoRA trained on the expert trajectories and the kept DAgger trajectories of both rounds? Alone (DL2-N against DL-N) and with the final system's modules (DL2-F against DL-F).

**Why.** DAgger's argument rests on iteration: each round labels the states that the current policy reaches by its own mistakes. The round-1 navigator was trained on corrections of the released checkpoint's mistakes; its own failures (40.6% of val-unseen episodes alone, 37.7% with the modules) come from states it now reaches, which round 1 never labelled. The standard algorithm aggregates the data of all rounds and trains on the aggregate.

**Data.** As in the DL record: the 10,365 R2R-CE v1-3 train episodes of the 53 houses on the cluster. No val-seen, val-unseen or test episode is used for training.

### Fixed design

- **DAgger trajectories (DL2-D).** As DL-D (upstream collector `streamvln_dagger.py` at `e48f6ff`, `dagger_p 0`, upstream's takeover tolerance and save rule, the same episodes in 24 parts), with the merged round-1 model (`streamvln_v1_3_dl`, the files hashed in its `merge.json`) as the policy. Upstream's collector starts a new memory session when a decision call crosses a 32-step boundary (`add_mem_or_not`), so the round-1 navigator's malformed chunks do not stop it.
- **Training (DL2-T).** A new LoRA on the released checkpoint with DL-T's settings: rank 64, alpha 128, dropout 0.05, the language model's projections only; one epoch, AdamW, learning rate 1 × 10⁻⁴ with a cosine schedule and 3% warm-up, weight decay 0, 16 sequences per optimizer step, seed 42, upstream's dataset and image augmentation. Data: DL-E's expert trajectories, DL-D's kept trajectories and DL2-D's kept trajectories. The DAgger part folders of both rounds are listed r = min(8, max(1, n_E / (n_D1 + n_D2) rounded half up)) times, the DL record's rule applied to the union. Hardware: G H200s of one node with gradient accumulation 8 / G, so the effective batch and the number of optimizer steps stay as in DL-T (the order of the data differs from a one-GPU run). G = 2 if a two-GPU pipeline test on the DL record's smoke data passes (a job resumes from its predecessor's checkpoint at the right step, both processes stop at the same step when the time budget is used, and the vision tower and projector equal the checkpoint's); otherwise G = 1.
- **Merge and smoke test.** As in the DL record: the adapter merged into the base weights; the merged model on the first 24 episodes of the SV2-dev manifest (val-seen), where only an invalid output or a technical error stops the experiment for repair.

### Tests

- **DL2-N: the round-2 navigator alone.** As DL-N with the round-2 model: the patch-v14 evaluator with every module off, M1's layout, layer-28 hidden states recorded, each third in nine parts, and the episodes that a misalignment leaves undone run again until every episode has completed or ended by misalignment once. An episode that the evaluator ends with `memory_session_misaligned` counts as a failure of the system whose run ended it, as in DL-N. Third a first: if its ΔSR against DL-N (paired over third a; DL-N's misaligned episodes are failures too) is below −1 point, the experiment stops there. Otherwise thirds b and c run, and ΔSR against DL-N and against M1 over all 1,839 episodes is reported with the look-back record's endpoints (95% bootstrap CI over episodes and over scene clusters, 2,000 resamples, seed 20261028; exact McNemar test).
- **DL2-F: the round-2 navigator with the final system's modules.** DL-F's modules and settings (probe gate N 16, R 1, high threshold 0.9; collision recovery K 4; mirror ensemble), with the probe refitted on DL2-N's own stops by DL-F's recipe (`export_probe_gate.py` defaults; `probe_geometry.py --own-outcomes`). DL2-F runs only if DL2-N passes its third-a rule. **Primary endpoint: DL2-F against DL-F over all 1,839 episodes, an improvement if the CI's lower bound is above 0 and p < 0.05.** Also reported: DL2-F against M1. Check: the actions before DL2-F's first intervention equal DL2-N's, except where the gate's chunk cut follows a malformed chunk.
- **Final system.** DL2-F if it is an improvement over DL-F by this rule; otherwise DL-F stays the final system, and DL2-F's result is reported.
- **Comparison tool.** `scripts/compare_systems.py` (added with this record): two systems, each a set of runs, paired over M1's episodes or over the episodes of `--within` manifests. An episode's outcome in a system is its completed record, or a failure if a run of that system ended it with a technical error of the `--count-as-failure` prefix; an episode that a system neither completed nor ended so makes the tool refuse. Same bootstrap and test as `analyze_probe_gate.py`.
- **Expectation, stated in advance.** DL2-N against DL-N: 0 to +2 points; DL2-F against DL-F: 0 to +2 points. Later DAgger rounds usually gain less than the first. A loss is possible: the training may fit the 53 houses further (the DAgger data are listed r times).
- **Caveats.** One round, one configuration, no tuning. The modules and the probe recipe were designed on val-unseen failures in the look-back record; the primary comparison is with DL-F, whose design was fixed before.

### Cost, stated in advance

About 11 GPU-hours for DL2-D (as DL-D), 7 to 9 for DL2-T and about 8 for the tests.

## Reproducible setup

- Checkout `VLM-Navigation-dl2` with its own data root (`lora2`): links to the DL record's training episodes, expert trajectories (DL-E), DAgger trajectories (DL-D, as `dagger_r1`) and training environment, and its own DAgger trajectories (DL2-D), adapter and merged model. The runtime root is the DL record's (`vln-runtime-lora`, a clean upstream clone at `e48f6ff`).
- The val-unseen tests use the patch-v14 checkout and its runtime root with the merged round-2 model as the model directory, as in the DL record.

## Run log

| Time (2026-11-01; from the 23:06 row on, after midnight 2026-11-02) | Step | Record |
| --- | --- | --- |
| 11:30–11:43 | Setup: checkout `VLM-Navigation-dl2` at `0f07cd8` with its own data root `lora2` (links to the DL record's training episodes, expert trajectories, DL-D's trajectories as `dagger_r1`, training environment and base checkpoint). DL2-D submitted at 11:34 as DL-D was run: 24 parts in 8 jobs of three processes (1 h 40 min limit), with the merged round-1 model as the policy; four jobs started at once. In their first 7 minutes each part did 31 to 54 episodes and kept about a fifth of them (DL-D: 24.4% over all episodes). The two-GPU pipeline test of DL2-T (the DL record's smoke data in `smoke_t2`, with two DAgger folders) was submitted and waits for GPUs | jobs 1523483–1523491 |
| 11:43–13:46 | DL2-D: the first four jobs completed at 12:49–13:03 (1 h 14 min to 1 h 27 min); the other four started at 12:58 and had 8,209 of the 10,365 episodes done at 13:45. The two-GPU pipeline test had not started by then: every GPU of the usable nodes was allocated, and a two-GPU job needs two GPUs and 24 CPUs free on one node. So that training does not wait for it, DL2-T was queued with G = 1, the protocol's fallback: one job with a 465-minute budget and an 8 h 15 min limit, which starts when the DL2-D jobs end and stops at once if a part has no annotations, and a 1-hour follow-up link. The test stays queued; if it passes before DL2-T starts, DL2-T moves to G = 2 | jobs 1523744–1523745 |
| 13:46–14:29 | DL2-D complete at 14:28 (8 jobs, all within their limit, 10.9 GPU-hours): each of the 10,365 episodes once, 2,438 kept (23.5%; DL-D 24.4%). The expert took over in all but 490 episodes (4.7%; DL-D 3.7%), and 12 of those 490 were kept. The kept trajectories have a median of 72 actions (at most 164) and give 6,897 training segments (DL-D: 7,144). Mix for DL2-T: 14,041 DAgger segments of both rounds against 24,537 expert ones, so the DAgger parts are listed r = 2 times (53% of 52,619 segments): 3,288 optimizer steps, about 7.7 h at DL-T's 8.4 s per step. The queued DL2-T job, whose 465-minute budget was too short for that, had not started; it was replaced by one with a 500-minute budget and a 9-hour limit, with the follow-up link as before. The two-GPU test is still queued | jobs 1523483–1523490, 1523744–1523745 (cancelled), 1523811–1523812 |
| 14:29–14:31 | The tests were queued behind DL2-T so that they start without the workstation, as in the DL record: a one-CPU gate job runs after the training job and ends with exit 0 only when the merged round-2 model is in place (it then cancels the follow-up link); the smoke test (`dl2s_seen24`) and DL2-N third a in nine parts of 68–69 episodes (`dl2n_m1_a_r0_p1`–`p9`, layer-28 hidden states recorded) wait for it. Their file preflight passed with the round-1 model folder in place of the round-2 one. The two-GPU test was cancelled without running: moving DL2-T to two GPUs after this would mean cancelling the queued training job, which the gate waits for, so DL2-T stays on one GPU, the protocol's fallback | jobs 1523491 (cancelled), 1523818–1523828 |
| 14:31–17:10 | DL2-T started at 17:05 on one H200 (job 1523811), after 2.6 hours in the queue behind about 70 single-GPU tasks of another account with a higher fair-share priority. Start report: step 0, LoRA B norm 0, the vision tower and projector equal to the checkpoint's (425 tensors, difference 0). Mix as computed: 4,963 DAgger trajectories of both rounds (14,041 segments) listed twice and 10,365 expert trajectories (24,537 segments), 52,619 segments, 3,288 optimizer steps. The first steps take 8.7 s, so the training needs about 480 of its 500 minutes | job 1523811 |
| 17:10–23:10 | DL2-T at step 2,485 of 3,288 at 23:06 (8.75 s per step, end expected near 01:05; checkpoints every 200 steps). So that the protocol's later steps do not wait for the workstation (its VPN session ends at 03:10), they run as a chain under `nohup` on the login node (`dl2_chain.sh`), which stops with a log line at the first unexpected state: the gate's outcome and the merge; the smoke test (no invalid output and no technical error other than misalignment); DL2-N third a completed by re-runs; the third-a rule against DL-N (`compare_systems.py`), which ends the experiment if ΔSR is below −1 point; thirds b and c in nine parts each with re-runs; the DL2-N tests against DL-N and M1; the probe refit (geometry with DL2-N's own outcomes, export on prod); DL2-F in nine parts; and DL2-F's tests: the primary comparison with DL-F, the comparison with M1 and the check against DL2-N. Its helpers were tried on the DL record's complete runs (coverage of DL-N third a: 608 completed and 5 misaligned of 613) | job 1523811 |
| 23:10–01:12 | DL2-T complete at 01:03 (3,288 of 3,288 steps in 476.8 minutes, about 8.0 GPU-hours, within its 500-minute budget): the training loss, averaged over 500 steps, fell from 0.062 (steps 1–500) to 0.023 (steps 3,001–3,288; DL-T ended at 0.011 with its DAgger data listed three times). The merge wrote `lora2/models/streamvln_v1_3_dl` (392 LoRA tensors). The gate found the merged model at 01:03 and cancelled the follow-up link. Smoke test (01:03–01:09, 24 val-seen episodes): all 24 completed, with no invalid output and no technical error, so the experiment goes on (its SR is not used). Eight of DL2-N third a's nine parts started at once | jobs 1523811–1523812, 1523818–1523828 |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
