# Memory Retrieval and Goal Verification: Literature Survey and Gap Candidates

English | [简体中文](README.zh-CN.md)

Working directory for the follow-up to the course proposal *Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification* (2026-09-18). It records the literature lineage behind the proposal and the candidate gaps considered before choosing an implementation direction.

| File | Content | Status |
| --- | --- | --- |
| [2026-10-10_survey_and_gaps.zh-CN.md](2026-10-10_survey_and_gaps.zh-CN.md) | Four technical lineages (video-LLM history memory, explicit retrieval memory, query-aware keyframe selection, stopping and verification, JEPA/world models), a check of the original hypothesis against the literature and the 804-failure analysis, and five candidate gaps with minimal experiments, compute estimates, and submission risk | Survey; no new experiment has been run |
| [2026-10-12_g1_review_and_rsi.zh-CN.md](2026-10-12_g1_review_and_rsi.zh-CN.md) | Review of the G1 results against the literature and open-source code (training never contains a memory-less non-initial window; format vs content probes; STOP collapse; OSR inflation), an executable revision checklist (M1–M12, R1–R6), a gap-by-gap reassessment with HPC versions and reported training costs, and a Recursive/Reflective Self-Improvement branch proposal (Frame-Voyager-style policy-scored memory selector on the train split, P1 protocol) | Review; recommendations only |
| [notes/](notes/) | Raw research notes per lineage, with arXiv IDs and URLs for every quoted number; `project_context.md` summarizes the repository facts the survey was checked against | Evidence for the survey; English only |

## How to read the numbers

- Numbers quoted from papers are author-reported values on their own protocols and must not be compared directly with this project's formal baseline (SR 56.28%, SPL 0.5005 on all 1,839 `R2R_VLNCE_v1-3 / val_unseen` episodes; see the [baseline record](../../experiments/2026-09-16_r2r_baseline.md)).
- Full-set runtime figures in the survey are extrapolated from the measured 6.54-hour baseline on two GPUs and are labeled as estimates.
- Items the notes could not confirm (for example, a HAMT arXiv ID that differs between notes, third-party VRAM estimates, and unreleased supplements) are marked as unconfirmed in the text and must be verified before citation.
- The survey proposes experiments; it does not claim any navigation gain. Gains are reported only through [experiment records](../../experiments/TEMPLATE.md) under the same protocol as the baseline.

## Candidate gaps (summary)

1. Counterfactual memory-utilization diagnostic on the frozen StreamVLN checkpoint (memory removed, replaced by another route's views, or chosen with the reference path).
2. Training-free instruction- or progress-aware re-selection of the 8 memory frames in place of uniform stride sampling.
3. Comparative STOP verification on the frozen policy with false-STOP and false-reject accounting on the full validation set.
4. Retrieval keyed to unresolved instruction conditions combined with verification (the proposal's core).
5. Offline indoor view re-identification benchmark comparing V-JEPA 2.1, DINOv2, and SigLIP.

G1 is implemented as the [memory-probe diagnostic](../../experiments/2026-10-10_g1_memory_probe.md) (full `none` complete; `oracle`/`foreign` running; protocol amended on 2026-10-12 with format-preserving controls).

The selection among these is a team decision and will be recorded as a [design decision](../../decisions/TEMPLATE.md) once made.
