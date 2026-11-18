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

- [StreamVLN evaluation on Madar HPC (H200) and G1 follow-ups](2026-10-27_hpc_madar_streamvln.md): completed M0–M4, H200 cross-hardware replication, all G1 modes and the reminder arm.
- [Training-free stop verifier with JEPA-retrieved evidence](2026-10-28_stop_verifier.md): completed pre-registered verifier comparison; JEPA evidence was a null result on the full split.
- [Look-back stopping and the final system](2026-10-29_lookback_stopping.md): follow-up to the stop verifier; look-back variants null on val-unseen, extensions 2–7 and a pre-registered final system (probe gate, collision recovery, mirror ensemble) at SR 59.87 against M1's 56.39; completed.
- [DAgger fine-tuning with LoRA](2026-10-31_dagger_lora.md): completed one DAgger round and language-only LoRA; DL-N reached SR 59.43% and DL-F 62.26% on val-unseen against M1.
- [A second DAgger round](2026-11-01_dagger_round2.md): rollouts by the round-1 navigator and a fresh LoRA on both rounds' data; stopped by its third-a rule (1.31 points below DL-N on third a), so DL-F stays the final system.
- [Continuing the round-1 navigator](2026-11-02_dagger_continue.md): a LoRA on top of the round-1 model, trained on the corrections of its own rollouts; complete: the navigator alone gains 1.52 points on round 1 (not significant), and with the modules it does not improve on the final system.
- [A further round on the continued navigator](2026-11-02_dagger_further.md): one more turn of the same loop, with rollouts of the navigator that DL3 produced; stopped before training, as it had no route to a useful result.
- [Exploring rollouts with the expert's labels](2026-11-02_dagger_relabel.md): the navigator keeps exploring, every visited state is labelled by the expert and nearly all rollouts are kept; the navigator alone reaches SR 64.98, +4.02 over DL3-N (an improvement by the rule, also on the two thirds the go/no-go rule did not use) and +8.59 over the released checkpoint; the modules are not tested.
- [The DL5 navigator with the three modules](2026-11-03_dl5_final_system.md): the modules on the best navigator, the probe fitted on val-seen only; with the modules SR 67.05, +2.07 over the navigator alone, at the edge of the improvement rule (episode CI [0.00, +4.03]), so the course report's final system is the DL5 navigator alone (64.98).
- [Reproducing LightNav-0 on our cluster](2026-11-02_lightnav_reproduction.md): the released checkpoint with its own evaluation, as a possible base; SR 67.70 against the reported 68.5; no further work started, and not used in the report.
- [The memory ladder on a second navigator](2026-11-03_lightnav_memory.md): LightNav-0 under the CVPR study's memory conditions (removed, current, black, shuffled, reversed), paired with its unchanged memory; complete: deleting the memory leaves 99.95% of the episodes without STOP, and, unlike StreamVLN, black frames (95.5% never stop) or copies of the current view (43.8%) do not bring stopping back; runs by a collaborator through the [runbook](../cvpr_memory_runbook.md).
- [Two additions to the StreamVLN memory ladder](2026-11-03_streamvln_memory_additions.md): True-route pick that must choose frames other than the standard ones (patch v15), and whether the hidden state still encodes arrival when the memory is deleted; complete: the distinct pick changes SR by −1.41 [−2.99, +0.22], and without the memory the probe's AUROC falls from 0.90 to 0.54 (0.63 for a probe fitted without the memory: the arrival information is mostly gone, not moved); runs by a collaborator through the [runbook](../cvpr_memory_runbook.md), part B, whose standard run equals HPC-M1 in every episode, and the follow-up on our side.
- [The fine-tuned navigator and its modules on RxR-CE](2026-11-09_rxr_transfer.md): an untouched second benchmark (English val-unseen, 3,669 episodes) for the released StreamVLN, the DL5 navigator and DL5 with the modules (3,570 valid episodes after excluding 99 unreachable ones); complete: +1.34 points for the navigator and +1.15 more for the modules, neither a clear difference; demo videos included.
- [LangMap project integration and public-scene GPU acceptance](2026-10-15_langmap_public_acceptance.md): four-task actions, six-task distance audit, reproduction steps and scoring limits.
- [G1 memory-utilization diagnostic](2026-10-10_g1_memory_probe.md): paired memory counterfactuals on frozen StreamVLN; the remaining controls and H200 replication are recorded in the completed HPC record.
- [Full failure analysis](2026-09-17_failure_analysis.md): all 804 failures, success controls, exact rules, sensitivity and next experiments.
- [Reviewed failure cases](2026-09-17_failure_case_review.md): observed bottlenecks in seven selected failures and one success control.
- [Baseline context](2026-09-17_baseline_context.md): seven representative methods, explicit versions and source-backed comparisons.
- [Historical public-model closed-loop diagnostic](diagnostic_public_loop.md): a summary of measured behavior, not an R2R benchmark.
- [Real R2R baseline](2026-09-16_r2r_baseline.md): fixed data, model, and staged measurements.
- [Scene and scoring acceptance](2026-09-16_r2r_scene_protocol_acceptance.md): original start states, sensors, independent scoring, and video checks.
- [Additional acceptance of the generic interfaces](2026-09-16_generic_runtime_hardening.md): interruptions, paths, asset identity, and navigation-mesh protection.

Tests of a new API require new records; passing historical runs do not automatically establish that refactored interfaces pass.
