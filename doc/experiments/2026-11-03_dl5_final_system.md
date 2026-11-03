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
- Status: protocol fixed; runs submitted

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

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
