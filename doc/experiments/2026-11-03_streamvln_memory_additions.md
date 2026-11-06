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
- Status: protocol fixed; code in place (patch v15); runs not started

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
| 2026-11-06 | Technical failure in the collaborator's first `cvpr_none` run (two GPUs, six ranks): the launcher gave the three ranks on the second GPU EGL device 1, but each rank sees only its own GPU, as device 0, so they failed at their first episode and the run stopped at the 920 episodes of the other three. The device enters the run's fingerprint, so the run could not be resumed with the right one; it was started again from the beginning under the same run id with `--sim-gpu-ids 0,0`, the partial output kept under another name. The launcher now gives every procs rank device 0 and refuses any other; 304 unit tests pass | collaborator's report; `integrations/streamvln/scripts/run_eval.sh`, `tests/test_benchmark_pipeline.py` |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
