# Experiment: the DL5 navigator with the three modules, its probe fitted without test houses (new final system)

English | [简体中文](2026-11-03_dl5_final_system.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-11-03 (Asia/Dubai)
- Experiment IDs: `DL5-S` (the DL5 navigator alone on all 778 val-seen episodes, layer-28 hidden states recorded: the probe's data), `DL5-P` (the probe), `DL5-F` (the DL5 navigator with the three modules on all 1,839 val-unseen episodes); paired with `DL5-N` of the [DL5 record](2026-11-02_dagger_relabel.md), `DL-F` of the [DL record](2026-10-31_dagger_lora.md) and `HPC-M1`
- Category: `comparison`
- Review status: draft
- Background: DL5-N, the navigator trained on its own rollouts labelled by the expert at every state, reached SR 64.98 alone, an improvement over DL3-N by the rule and 2.72 points above the course report's final system DL-F (episode CI [+0.33, +5.06], p = 0.03). The DL5 protocol says that the modules are tested on it in a separate record, with a probe fitted without any val-unseen house. On 2026-11-03 the user asked to make it the new final system of the course report
- Maintenance: protocol below written before any run of this record. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: complete. By the rule the modules do not improve on DL5-N (+2.07 [0.00, +4.03], p = 0.045), so the course report's final system is DL5-N (SR 64.98); DL5-F (SR 67.05) is reported alongside

## Question and protocol fixed in advance

**Question.** Do the three modules (probe stop gate, collision recovery, mirror ensemble) still add to the DL5 navigator when the probe never sees a test house?

**Design.** The DL5 merged model and the patch-v14 checkout of the DL5 tests. DL5-S: the navigator alone on all 778 val-seen episodes (53 training houses, none of the 11 val-unseen houses), in three parts, with layer-28 hidden states. DL5-P: one probe fitted on all DL5-S decision calls (layer 28; standardize, PCA 256, logistic regression, C 0.01; label: within 3 m of the goal), threshold τ at the score below which 2% of DL5-S's correct stops fall, written for every val-unseen house (`export_probe_gate.py --single-for`). DL5-F: the modules with DL-F's settings (gate: N 16, R 1, high 0.9; recovery K 4; mirror ensemble) on all 1,839 val-unseen episodes in nine parts (M1's thirds, three parts each).

**Endpoints.** Primary: DL5-F against DL5-N over all 1,839 episodes; an improvement if the episode CI's lower bound is above 0 and p < 0.05. Also: against DL-F and against M1; the gate's rejections; the share of episodes in which DL5-F acts as DL5-N before its first intervention (check). Bootstrap with 2,000 resamples (seed 20261028) over episodes and over scene clusters; exact McNemar test; misaligned episodes count as failures.

**Decision fixed in advance.** The course report's final system becomes DL5-F if it improves over DL5-N by the rule; otherwise it becomes DL5-N, the navigator alone, which already improves over DL-F by the rule. Either way the report shows both, with this record's caveats.

**Expectation, stated in advance.** The modules add 0 to +3 points over DL5-N: they added 3.48 on the released navigator, 2.52 on DL-N and 0.76 on DL3-N, and a stronger navigator leaves fewer failures for them to repair.

**Caveats.** The probe no longer sees a test house, but the modules were designed after examining the released navigator's val-unseen failures, and val-unseen has decided among the fine-tuning variants. One run.

**Cost, stated in advance.** About 1.5 GPU-hours for DL5-S, about 9 for DL5-F (the mirror ensemble doubles the navigator's calls); the probe is fitted on CPUs.

## Reproducible setup

Checkout `VLM-Navigation-v14` (patch v14) with the DL5 model (`lora5/models/streamvln_v1_3_dl`); the val-seen manifest is the SV2 record's `sv2_dev.json` (all 778 val-seen episodes); scripts `probe_geometry.py`, `export_probe_gate.py --single-for` (added for this record, unit-tested), `compare_systems.py`, `analyze_probe_gate.py`. The steps run as one chain on the login node (`lora5/tmp/dl5f_chain.sh`).

## Run log

| Time (2026-11-03) | Step | Record |
| --- | --- | --- |
| 22:46 | Chain started (`lora5/tmp/dl5f_chain.sh`): DL5-S in three parts of 259, 260 and 259 val-seen episodes, each with a one-hour limit | jobs 1548535–1548537 |
| 2026-11-04 07:36–08:20 | DL5-S ran after about nine hours in the queue (38 to 43 minutes per part): 778 of 778 episodes, no misalignment, no technical error. Geometry: 19,783 decision calls. DL5-P fitted on all of them (53 val-seen houses): τ 0.265; on its own val-seen stops it rejects 18 of 181 wrong stops (9.9%) and 11 of 570 correct ones (1.9%); in-sample AUROC 0.72 at the executed stop | probe export job 1550760; `lora5/analysis/dl5s_probe_geometry.json`, `probe_gate_l28_dl5_seen.json` |
| 08:21–09:21 | First DL5-F attempt: a technical failure. The probe file named the val-unseen houses without their scene path, while the stop gate looks a probe up by the episode key's scene id (`mp3d/<house>/<house>.glb`), so all nine parts stopped at their first episode, with no result. The parts' preflight had not caught it, because it runs without the gate | jobs 1550761–1550769 (FAILED); outputs moved to `outputs/attempts/*_bare_house_ids` |
| 09:45–09:47 | Chain 2 (`dl5f_chain2.sh`): the same fit written for the scene ids (`export_probe_gate.py --single-for` now refuses any other form; commit `33ac4d6`), checked before submission to cover all 11 val-unseen houses; DL5-F submitted again, with a one-hour limit per part (DL-F's parts took 39 to 47 minutes) | export job 1550803; probe sha256 `68353e6b692702c7…`; jobs 1550807–1550815 |
| 09:47–12:46 | DL5-F ran: three of nine parts finished within their one-hour limit, six reached it (a technical failure; DL5-F's parts take about as long as DL-F's 39 to 47 minutes plus queueing variation). 1,823 of 1,839 episodes completed, none misaligned | jobs 1550807–1550815 (6 TIMEOUT) |
| 12:48–12:56 | Chain 3 (`dl5f_chain3.sh`): the 16 episodes no DL5-F part had completed (15 of third b, 1 of third c) run again with the same settings; all 1,839 episodes then completed exactly once; the tests ran (results below) | jobs of `dl5f_m1_b_r1`, `dl5f_m1_c_r1`; `lora5/analysis/dl5f_vs_dl5n_abc.json`, `dl5f_vs_dlf_abc.json`, `dl5f_vs_m1_abc.json`, `dl5f_vs_dl5n_check.json` |
| 2026-11-10 22:40–23:05 | Demo videos: six val-unseen episodes chosen from the paired outcomes of M1, DL5-N and DL5-F by the rule of the RxR record, run again with `--save-video` from this checkout and runtime with the same settings (`r2rdemo_b`, `r2rdemo_n`, `r2rdemo_f`); all 18 re-runs reproduce the main runs exactly (actions, outcome, steps, final distance). Composed side by side with column titles, decoded in full and reviewed | [doc/demos/2026-11-10_r2r_final_system](../demos/2026-11-10_r2r_final_system/README.md); jobs 1568806–1568808 |

## Results

| Comparison (all 1,839 episodes) | SR | ΔSR [episode CI] | Scene CI | +/− | p | ΔSPL |
| --- | --- | --- | --- | --- | --- | --- |
| **DL5-F against DL5-N (primary)** | 64.98 → 67.05 | **+2.07 [0.00, +4.03]** | [+0.65, +3.46] | 189/151 | 0.045 | +0.80 [−0.85, +2.47] |
| DL5-F against DL-F | 62.26 → 67.05 | +4.79 [+2.39, +7.23] | [+1.17, +8.39] | 310/222 | 0.00016 | +6.43 [+4.32, +8.57] |
| DL5-F against M1 | 56.39 → 67.05 | +10.66 [+7.99, +13.21] | [+8.16, +13.30] | 388/192 | 3.0 × 10⁻¹⁶ | +9.37 [+7.10, +11.68] |

The lower bound of the primary interval is exactly 0.000 (2,000 resamples, seed 20261028). Check: before its first intervention DL5-F acted as DL5-N in every episode (no prefix mismatch). The gate rejected 104 stops (66 wrong, 38 correct): 22 rejected wrong stops became successes and 19 rejected correct stops became failures. The recovery acted in 116 episodes (1,109 escapes), and the mirror ensemble chose the mirrored reply in 5,706 of 53,500 calls.

## Evidence, conclusions and limitations

- **Primary endpoint: not an improvement by the rule, at its edge.** The modules add 2.07 points to the DL5 navigator (p = 0.045; scene CI [+0.65, +3.46]), but the episode interval's lower bound is 0.00, not above 0. By the decision fixed in advance, the course report's final system is DL5-N, the navigator alone (SR 64.98, +8.59 [+5.98, +11.04] over M1).
- **DL5-F is reported too.** It reaches SR 67.05, 10.66 points above the released checkpoint and 4.79 above the previous final system DL-F (both intervals well above zero), with the probe fitted on val-seen only. Its gain over the navigator alone is at the edge of the rule and small in SPL (+0.80, CI including zero).
- **Pattern across navigators.** The modules add 3.48 points on the released navigator, 2.52 on DL-N, 0.76 on DL3-N and 2.07 on DL5-N: on fine-tuned navigators their gain is smaller and less certain.
- **Limitations.** One run. The modules were designed on the released navigator's val-unseen failures, and val-unseen decided among the fine-tuning variants. Six parts reached their time limit and 16 episodes were run again; outcomes are per episode, so this does not change the pairing.
