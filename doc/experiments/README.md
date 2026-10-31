# Experiment Records

English | [简体中文](README.zh-CN.md)

Copy [TEMPLATE.md](TEMPLATE.md) before running an experiment. Use a filename such as `YYYY-MM-DD_<topic>.md`; each run with an independent configuration or manifest should have its own record and output directory.

## Experiment categories

| Category | Purpose | Reporting scope |
| --- | --- | --- |
| `diagnostic` | Check interfaces, actions, rendering, inference, or a closed system loop | Describe behavior and engineering operability only under the tested conditions |
| `baseline` | Measure the original method under an explicit benchmark protocol | Requires real tasks, a complete manifest, and valid scoring |
| `comparison` | Compare methods or ablations under a shared protocol | Record the sole changed factor and any inconsistencies; the baseline must be verifiable |

Use `modified_config` to mark deviations from the formal protocol, such as diagnostic scenes, artificial instructions, sensor changes, or step limits; it does not replace the experiment category.

Public records contain only sanitized settings and results. Store raw logs, scenes, weights, and runtime artifacts in controlled storage and associate them through evidence identifiers. Count technical errors, unexecuted episodes, and navigation failures separately; do not enter 0 for metrics of an incomplete benchmark.

## Existing records

- [StreamVLN evaluation on Madar HPC (H200) and G1 follow-ups](2026-10-27_hpc_madar_streamvln.md): running record for the HPC series (M0 environment acceptance, M1 H200 baseline and cross-hardware comparison, M2 remaining G1 modes); in progress.
- [Training-free stop verifier with JEPA-retrieved evidence](2026-10-28_stop_verifier.md): course report main result, pre-registered before development (goal checklist, frozen Qwen2.5-VL-7B judge, V-JEPA 2.1 keyframe memory; paired with HPC-M1); planned.
- [Look-back stopping and the final system](2026-10-29_lookback_stopping.md): follow-up to the stop verifier; look-back variants null on val-unseen, extensions 2–7 and a pre-registered final system (probe gate, collision recovery, mirror ensemble) at SR 59.87 against M1's 56.39; completed.
- [DAgger fine-tuning with LoRA](2026-10-31_dagger_lora.md): one DAgger round on R2R-CE train collected with the released checkpoint, LoRA on the language model, tested on val-unseen alone and with the final system's modules; protocol fixed.
- [LangMap project integration and public-scene GPU acceptance](2026-10-15_langmap_public_acceptance.md): four-task actions, six-task distance audit, reproduction steps and scoring limits.
- [G1 memory-utilization diagnostic](2026-10-10_g1_memory_probe.md): paired memory counterfactuals on frozen StreamVLN; full `none` / `oracle` / `foreign` / `current` / `shuffle` seed 0 done, `black`, `shuffle` seed 1 and `reverse` pending.
- [Full failure analysis](2026-09-17_failure_analysis.md): all 804 failures, success controls, exact rules, sensitivity and next experiments.
- [Reviewed failure cases](2026-09-17_failure_case_review.md): observed bottlenecks in seven selected failures and one success control.
- [Baseline context](2026-09-17_baseline_context.md): seven representative methods, explicit versions and source-backed comparisons.
- [Historical public-model closed-loop diagnostic](diagnostic_public_loop.md): a summary of measured behavior, not an R2R benchmark.
- [Real R2R baseline](2026-09-16_r2r_baseline.md): fixed data, model, and staged measurements.
- [Scene and scoring acceptance](2026-09-16_r2r_scene_protocol_acceptance.md): original start states, sensors, independent scoring, and video checks.
- [Additional acceptance of the generic interfaces](2026-09-16_generic_runtime_hardening.md): interruptions, paths, asset identity, and navigation-mesh protection.

Tests of a new API require new records; passing historical runs do not automatically establish that refactored interfaces pass.
