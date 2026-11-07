# Experiment: two additions to the StreamVLN memory ladder (CVPR memory study)

English | [简体中文](2026-11-03_streamvln_memory_additions.zh-CN.md)

## Identity and status

- Author: fangming (protocol and code: Claude; cluster runs: a collaborator under his own accounts and in a runtime he builds, following [the runbook](../cvpr_memory_runbook.md), part B)
- Date: from 2026-11-03 (Asia/Dubai)
- Experiment IDs: `MA-U` (`uniform`, with hidden states: the paired baseline and the probe's training data), `MA-OD` (`oracle_distinct`), `MA-R` (`none`, with hidden states), all on the 1,839 R2R-CE val-unseen episodes with the released StreamVLN checkpoint; `HPC-M1` and `HPC-M3` of the [HPC record](2026-10-27_hpc_madar_streamvln.md) are the references for `MA-U` and `MA-R`
- Category: `diagnostic`
- Review status: draft
- Background: the CVPR 2027 draft leaves two points open in its own text. (1) True-route pick (`oracle`) changed SR by −0.98 on the H200, but its frames coincide with the standard frames in 5.4 of 8 slots on average, and the draft announces "a variant that must pick different frames". (2) Its title claims a hidden stop signal: deleting the memory leaves 1,003 episodes that came within 3 m of the goal and then walked to the step limit. The SV2 record's probe reads from layer 28 whether the agent stands within 3 m (held-out house AUROC 0.83–0.95 on the standard run); whether that state survives without the memory block is not known
- Maintenance: protocol below written before any run of this record. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: complete (2026-11-07). The three runs and the analyses were made by the collaborator; `MA-U` equals HPC-M1 in every episode. Results and conclusions below. The exploratory follow-up analysis of the last section ran on our side and is complete as well (2026-11-07): a probe fitted under `none` itself reads AUROC 0.627

## Question and protocol fixed in advance

**Questions.** (1) Does choosing route-matching frames that differ from the standard ones change SR? (2) When the memory is deleted, does the navigator's hidden state still encode that it stands within 3 m of the goal, so that the failure lies in turning that state into STOP?

**Design.** Patch v15 (`integrations/streamvln/patches/streamvln.patch`) adds the memory mode `oracle_distinct` to the evaluator: as `oracle`, route anchors are the earlier frames within 2 m of each reference node whose heading best matches the route, but no slot may hold a uniform frame; slots without an anchor take the frames halfway between uniform frames, then the nearest other frames (`memory_probe.distinct_oracle_indices`). All other modes are unchanged from v14. Three full runs in one runtime: `uniform` and `none` record the layer-28 hidden state of every decision call (`VLN_HIDDEN_STATE_LAYERS=28`; decoding unchanged), `oracle_distinct` does not.

**Analyses.** (1) `analyze_memory_probe.py` pairs `oracle_distinct` and `none` with `uniform` (SR, SPL, bootstrap intervals over episodes and houses, McNemar test, stop endpoints, the determinism check on the first 32 actions); `summarize_memory_ladder.py` makes the table rows. (2) `probe_geometry.py --own-outcomes` labels every decision call of `uniform` and `none` with its geodesic distance to the goal; `export_probe_gate.py` fits one probe per house on the other ten houses of `uniform` (standardize, PCA 256, logistic regression, C 0.01); `probe_memory_transfer.py` scores each house's calls with its probe under both conditions.

**Endpoints.** (1) ΔSR of `oracle_distinct` to `uniform` with both intervals; mean overlap with the uniform frames (must be 0). (2) The AUROC of "within 3 m" over all calls under `none` and under `uniform`; under `none`, the share of the calls within 3 m of the episodes that reached the step limit that the probe scores above 0.5.

**Predictions, stated in advance.** (1) If re-selecting own frames offers no headroom, ΔSR of `oracle_distinct` stays below +1 point (episode interval). (2) If deleting the memory suppresses STOP without erasing the state that the agent has arrived: the AUROC under `none` lies within 0.05 of that under `uniform`, and more than half of the calls within 3 m in the episodes that reached the limit are scored above 0.5. If the AUROC under `none` falls by more than 0.05, the arrival state itself depends on the memory block. Either outcome is reported.

**Checks.** `uniform` must reproduce HPC-M1 (SR 56.39; same patch family, hardware and settings) and `none` HPC-M3 within its interval; every probe run has zero prefix mismatches against `uniform`; every condition holds all 1,839 episodes. A job that ends early resumes with `--resume`; no run is repeated because of its result.

**Cost, stated in advance.** About 4 GPU-hours each for `uniform` and `oracle_distinct`, about 15 for `none` (its episodes mostly run to the step limit), 23 in all; the analyses run on CPUs.

## Reproducible setup

The StreamVLN runtime as in [the reproduction guide](../reproduce_final_system.md), step 1, with patch v15; commands in [the runbook](../cvpr_memory_runbook.md), part B. Code: `integrations/streamvln/scripts/memory_probe.py`, `scripts/probe_memory_transfer.py`, tests in `tests/test_memory_probe.py` and `tests/test_probe_memory_transfer.py`.

## Run log

| Time (2026-11-03) | Step | Record |
| --- | --- | --- |
| 21:20 | Patch v15 written: one branch in the evaluator's memory selection, regenerated from upstream `e48f6ff` with v14 applied (the regenerated v14 equals the stored one byte for byte); 297 unit tests pass | `integrations/streamvln/patches/streamvln.patch`, `patches/previous/streamvln.v14.patch` |
| 2026-11-03 to 11-04 | The collaborator built the runtime in his own folders (runbook, step 7) and passed the 20-episode check. `cvpr_uniform` (3 h 51 min) and `cvpr_oracle_distinct` (3 h 53 min) completed on one H200 each: 1,839 episodes each, no technical error. `cvpr_none` (two H200, three ranks each) ended after 8 h with 920 of the 1,839 episodes | collaborator's job list |
| 2026-11-04 to 11-05 | The disk quota of the collaborator's project folder filled twice (technical failure); he moved the runs' write folders to his home folder. Two `--resume` jobs of `cvpr_none` ended after about 2 minutes, with no episode left for the three ranks that worked (cause: next row) | collaborator's log |
| 2026-11-06 | Technical failure in the collaborator's first `cvpr_none` run (two GPUs, six ranks): the launcher gave the three ranks on the second GPU EGL device 1, but each rank sees only its own GPU, as device 0, so they failed at their first episode and the run stopped at the 920 episodes of the other three. The device enters the run's fingerprint, so the run could not be resumed with the right one; it was started again from the beginning under the same run id with `--sim-gpu-ids 0,0`, the partial output kept under another name. The launcher now gives every procs rank device 0 and refuses any other; 304 unit tests pass | collaborator's report; `integrations/streamvln/scripts/run_eval.sh`, `tests/test_benchmark_pipeline.py` |
| 2026-11-06 to 11-07 | `cvpr_none` run again from the start with `--sim-gpu-ids 0,0`: complete in 8 h 17 min on two H200, 1,839 episodes, no technical error. The collaborator ran the analyses of step 9 and returned the aggregates and the per-episode results of `cvpr_uniform` | `doc/analysis/cvpr_streamvln_additions.json`, `cvpr_probe_memory_transfer.json`, `cvpr_probe_uniform_l28.json` |
| 2026-11-07 | Checks fixed in advance: `cvpr_uniform` equals HPC-M1 in all 1,839 episodes (same actions, outcome, SPL, final distance and seed); `cvpr_none` equals HPC-M3 in every aggregate and in both paired intervals; neither probe run has a prefix mismatch with `cvpr_uniform`; every run holds 1,839 episodes. The mean overlap of `oracle_distinct` with the uniform frames is not among the returned aggregates (see the limitations) | `doc/analysis/cvpr_uniform_vs_m1.json` |
| 2026-11-07 | The collaborator reported the memory statistics of the `oracle_distinct` analysis: 1,839 episodes with a memory record, 4,196 memory sessions (2.28 per episode), 3.06 route anchors per session on average and no session without one, mean overlap with the uniform frames 0.0, as required | his `oracle_distinct/report.json`, `probes[0].memory_statistics` |
| 2026-11-07 | Follow-up analysis, run under our own account (last section): `none` again with layer-28 hidden states in 27 parts, 11:25 to 17:03, 35 to 42 minutes each on one H200; every part complete in the first round, no technical error. The rerun equals HPC-M3 in all 1,839 episodes (success, SPL, final distance, steps and actions). Geometry labels for its 195,382 decision calls; both probe sets fitted and scored in one CPU job of 7 minutes. The standard probes refitted on our side give the collaborator's values to within 0.0001 (AUROC 0.901 under `uniform`, 0.536 under `none`) | `doc/analysis/cvpr_none_rerun_vs_m3.json`, `cvpr_probe_none_l28.json`, `cvpr_probe_none_transfer.json`, `cvpr_probe_uniform_refit_transfer.json` |

## Results

Every run holds all 1,839 val-unseen episodes; each condition is paired with `cvpr_uniform` (`MA-U`), which equals HPC-M1 episode by episode. Percentages and percentage points.

| Condition | SR | SPL | ΔSR [episode CI] | House CI | Gained / lost | McNemar p | Never stop | SR among stoppers | Forced-stop SR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `uniform` (MA-U) | 56.39 | 50.14 | | | | | 4.79 | 59.22 | 56.55 |
| `oracle_distinct` (MA-OD) | 54.98 | 48.61 | −1.41 [−2.99, +0.22] | [−2.85, +0.07] | 102 / 128 | 0.099 | 4.79 | 57.74 | 55.25 |
| `none` (MA-R) | 12.23 | 6.73 | −44.15 [−46.66, −41.60] | [−48.60, −40.52] | 59 / 871 | 3.6 × 10⁻¹⁸⁶ | 74.93 | 48.81 | 26.54 |

Probe transfer (layer 28; the calls of each house scored by the probe fitted on the other ten houses of `uniform`):

| Endpoint | `uniform` | `none` |
| --- | --- | --- |
| Decision calls (within 3 m of the goal) | 40,475 (5,250) | 195,382 (37,157) |
| AUROC of "within 3 m", all calls | 0.901 | 0.536 |
| AUROC per house | 0.83–0.95 | 0.39–0.57 |
| Mean probe score within / beyond 3 m | 0.449 / 0.079 | 0.043 / 0.025 |
| Episodes that reached the step limit after a call within 3 m | 3 | 1,002 |
| Their calls within 3 m scored above 0.5 | 18 of 341 (5.3%) | 359 of 31,829 (1.1%) |
| AUROC of correct against wrong stops, at the executed STOP | 0.715 (1,751 stops) | 0.611 (461 stops) |

## Evidence, conclusions and limitations

- **Question 1: choosing other route-matching frames offers no headroom.** `oracle_distinct` changes SR by −1.41 points ([−2.99, +0.22]; houses [−2.85, +0.07]; 102 episodes gained, 128 lost; p = 0.099), with the same never-stopped rate as `uniform` (4.79%). The whole episode interval lies below +1 point, as predicted for no headroom. With `oracle` (−0.98 [−2.61, +0.65]), neither way of choosing the agent's own frames by the true route raises SR.
- **Question 2: the arrival state depends on the memory block.** Under `none` the probes' AUROC falls from 0.901 to 0.536, by 0.365 (the rule fixed in advance: more than 0.05), and they score 1.1% of the calls within 3 m of the episodes that walked to the step limit above 0.5 (a surviving state needed more than half). By the rule fixed in advance, deleting the memory does not merely keep an arrival state from turning into STOP: the state that the probe reads is gone as well. The mean score within 3 m under `none` (0.043) is lower than the mean score beyond 3 m under `uniform` (0.079), as if every call were far from the goal; this fits the reading that without the block the model takes each segment for the start of an episode. The follow-up analysis (last section) fits the probe under `none` itself: AUROC 0.627, still more than 0.05 below 0.901, so by its own rule it is most of the arrival information, not only the direction that the standard probes read, that goes with the memory block.
- **Checks.** A runtime built independently under another account reproduces HPC-M1 in every episode and HPC-M3 in every aggregate and interval, so the new runs pair with the earlier H200 ladder as well as with `MA-U`. No prefix mismatch, and no technical error in the final runs. The distinct pick shares no frame with the uniform memory in any of its 4,196 memory sessions (mean overlap 0.0).
- **Limitations.** The main probes were fitted under `uniform`; the follow-up probe fitted under `none` answers whether another direction holds arrival (it reads AUROC 0.627). The two conditions are scored over different calls: under `none` 37,157 calls lie within 3 m, 86% of them from the 1,002 episodes that came within 3 m and then walked to the step limit, so the AUROCs are computed over different positions. One run per condition. The probe's labels use the goal position, so it is a diagnostic only.
- **Cost.** 3.8 GPU-hours for `uniform`, 3.9 for `oracle_distinct`, 16.6 for the complete `none` (two GPUs), and 16.2 lost in the first `none` attempt and its resumes. The follow-up took 17.0 GPU-hours on our account for the rerun of `none` with hidden states, and one CPU job of 7 minutes.

## Follow-up analysis, specified on 2026-11-07

Specified after the results above were known, so it is exploratory. It adds no run, only an analysis of the stored hidden states, and it is reported whatever it shows.

**Question.** The probes fitted on `uniform` find almost no arrival signal under `none`. Does the hidden state under `none` still encode arrival in another direction, or is the information gone?

**Design.** The probe recipe of the main analysis (standardize, PCA to 256 dimensions, logistic regression with C 0.01), fitted on the decision calls of `none` itself, one probe per house on the other ten houses (`export_probe_gate.py --geometry geometry_none.json`). `probe_memory_transfer.py` scores `none` with these probes and, for comparison, `uniform`. Commands: [runbook](../cvpr_memory_runbook.md), step 9b, one CPU job.

**Endpoint and reading, fixed before the analysis runs.** The AUROC of "within 3 m" over all calls of `none` under its own probes. If it lies within 0.05 of that of `uniform` under its own probes (0.901), arrival survives the deletion in another direction, and the reading becomes: the direction that the standard probes read is gone, the arrival information is not. If it lies more than 0.05 below, deleting the memory also removes most of the arrival information that a linear probe can read. Also reported: the AUROC per house, the share of the calls within 3 m of the episodes that reached the step limit scored above 0.5, and these probes' AUROC on `uniform`.


**Cost.** One CPU job, under an hour.

**Where it runs (decided 2026-11-07, before any of its results).** Under our own account rather than the collaborator's: the hidden states of `MA-R` stay in his folders, which we do not read. So `none` is run again with layer-28 hidden states (released checkpoint, checkout `VLM-Navigation-v14`, 27 parts of about 68 episodes, one H200 and three processes each); it must equal HPC-M3 episode by episode, as `MA-R` does. The standard condition uses the SV2 probe runs `probe_m1_a/b/c`, whose actions equal HPC-M1 in all 1,839 episodes; its probes are refitted from them by the same recipe, so its AUROC is computed again on our side rather than taken from `MA-U`. Chain and analysis code: a `git archive` export of `d8e9ba7`.

**Status.** Complete (2026-11-07 17:11).

**Result.** The rerun of `none` equals HPC-M3 in all 1,839 episodes (success, SPL, final distance, steps and actions), so the probes see the hidden states along the trajectories of `MA-R`. The first two columns are the standard probes, refitted on our side; they agree with the collaborator's values (results above) to within 0.0001.

| Probes fitted on → calls scored | `uniform` → `uniform` | `uniform` → `none` | `none` → `none` | `none` → `uniform` |
| --- | --- | --- | --- | --- |
| AUROC of "within 3 m", all calls | 0.901 | 0.536 | **0.627** | 0.805 |
| AUROC per house | 0.83–0.95 | 0.39–0.57 | 0.57–0.76 | 0.59–0.93 |
| Mean probe score within / beyond 3 m | 0.449 / 0.079 | 0.043 / 0.025 | 0.226 / 0.185 | 0.395 / 0.203 |
| Calls within 3 m of the episodes at the step limit scored above 0.5 | 18 of 341 (5.3%) | 359 of 31,829 (1.1%) | 396 of 31,829 (1.2%) | 45 of 341 (13.2%) |
| AUROC of correct against wrong stops | 0.715 (1,751 stops) | 0.611 (461) | 0.571 (461) | 0.508 (1,751) |

- **Reading by the rule fixed in advance.** The endpoint, 0.627, lies 0.274 below 0.901, more than 0.05: deleting the memory also removes most of the arrival information that a linear probe can read, not only the direction that the standard probes use. A little remains: every house lies above 0.5 (0.57–0.76) and above the transferred probes. But the episodes that came within 3 m and then walked to the step limit still have only 1.2% of their calls within 3 m scored above 0.5, against 1.1% with the transferred probes.
- **Descriptive, not covered by the rule.** The probes fitted under `none` read arrival better on `uniform` than on `none` itself (0.805 against 0.627). The weak signal they find without the memory thus lies along a direction that also carries arrival with the memory in place; nothing here points to a separate code for arrival that appears only without the memory. Among the calls that ended in STOP on `uniform` they do not tell correct from wrong stops (0.508, against 0.715 for the standard probes).
- **Limitation.** The two conditions are scored over different calls (see the limitations above).
- **Cost.** 17.0 GPU-hours for the rerun (27 jobs of 35 to 42 minutes) and one CPU job of 7 minutes on 64 cores.
