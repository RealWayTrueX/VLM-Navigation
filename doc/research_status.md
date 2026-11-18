# Research Status and Scope of Evidence

English | [简体中文](research_status.zh-CN.md)

This page summarizes progress that can be described publicly. Historical deployment records, tests of the new framework, and formal benchmarks are recorded separately; future updates must link to specific experiment or test records.

| Item | Conclusions currently supported | Conclusions not yet supported |
| --- | --- | --- |
| Historical model closed loop in a public three-dimensional scene | Completed an actual observation–inference–action execution–new observation loop | R2R-CE success rate, failure rate, or the magnitude of a method's improvement |
| New `vln_robot` interfaces | Standard tests, real sensor comparisons, a model closed loop in a public scene, and additional GPU checks passed; a real R2R single-episode diagnostic completed | Comprehensive equivalence for the full real R2R protocol, multiple GPUs, and long trajectories |
| `grid` + `scripted` | Completed two-dimensional action diagnostics using JSON examples and manually constructed R2R-format samples | Three-dimensional navigation, language understanding, or StreamVLN performance |
| LangMap public pilot and project adapter | Standalone checks covered 226 starts/goals; project backend CPU integration tests, H200 four-task action diagnostic and six-task distance audit completed with no technical errors | Official scoring equivalence, the cause of annotation precomputed-distance differences, or model improvements; see [runtime record](worklogs/2026-10-15-langmap-runtime.md) |
| Formal R2R-CE baseline | Completed all 1,839 v1-3 / val_unseen episodes; SR 56.28%, failure rate 43.72%, SPL 0.5005; 100% coverage, no technical exceptions, and independent CPU scoring and trajectory audits passed | Bit-for-bit reproduction of the authors' run state, or navigation gains from a new method |
| Madar H200 replication and G1 controls | M1 SR 56.39% is equivalent to the 4090 baseline within ±2 pp; all eight memory modes and the reminder arm were completed, reproducing the memory ladder | Generalisation beyond this checkpoint, hardware pair and 11-house split |
| STOP verifier and JEPA evidence | JEPA-retrieved keyframes produced SR 56.33% (ΔSR −0.05 pp [−0.22, +0.11]); the tested verifier did not improve the full split | JEPA usefulness for planning, representation learning, or another verifier design |
| Run-time modules | Probe gate + collision recovery + mirror ensemble on the released navigator reached SR 59.87% (+3.48 pp [1.58, 5.28]) against M1 under the paired protocol | Unbiased transfer to untouched houses or other models |
| DAgger + LoRA and the final system | Three R2R-train rounds: 59.43% (DL-N), 60.96% (DL3-N), 64.98% (DL5-N, +8.59 pp [5.98, 11.04] against M1). DL5-N alone is the course report's final system; with the three modules it reaches 67.05%, +2.07 pp [0.00, 4.03] over DL5-N, which does not pass the rule fixed in advance ([record](experiments/2026-11-03_dl5_final_system.md)) | Multi-seed training variance; which of round 3's three changes causes its gain; gains free of the val_unseen choices |
| RxR-CE transfer | On 3,570 English val_unseen episodes, no choice of ours having used RxR-CE: released 57.31%, DL5-N 58.66% (+1.34 pp [−0.50, 3.25]), with the modules 59.80% ([record](experiments/2026-11-09_rxr_transfer.md)) | A clear gain on longer instructions; other languages |
| Future method comparisons | A fixed full baseline is available; modules can be implemented on separate development data and controlled comparisons can be designed | Claims of outperforming the baseline without comparison under the same protocol, or claims that dual-GPU training resources have been validated |

## Completed Public-Scene Diagnostics

See [modular migration acceptance](experiments/modular_migration.md) for the new framework's results. The final generic CLI executed 47 steps in a public scene before outputting STOP,
but no task-goal scoring was performed, so this does not establish a success rate or an improvement over the historical run.

This round added interruption states, path constraints, asset content identities, and protection against navmesh rebuilding.
CPU checks and real Habitat retests passed; maximum differences across 13 observations were 0 for RGB, depth, GPS, and compass.
The generic entry point also completed real R2R episode 1460: STOP after 65 steps, 17 model calls, and no invalid outputs.
This diagnostic used the generic runner's seed scheme, which differs from formal evaluation, and had `benchmark=false` with no goal scoring.
Its difference from the formal 56-step result cannot be treated as a regression or as evidence of formal protocol equivalence.
See the [additional acceptance record](experiments/2026-09-16_generic_runtime_hardening.md).

The historical run executed 48 steps with 12 actual model calls in a public test scene, with a measured trajectory length of approximately 8.76 meters. It neither output nor executed STOP within that diagnostic's step limit. The run used a manual instruction and a modified limit of 48 steps, with goal scoring disabled.

This demonstrates that the model and simulator can complete an actual closed loop. "No STOP" is an observation from this diagnostic; it cannot be used to estimate the R2R failure rate or identify a particular model defect. See the [sanitized experiment summary](experiments/diagnostic_public_loop.md).

## Completion Criteria for the Formal Benchmark

1. Obtain authorized MP3D scenes and matching navigation files, and verify the data version and preselected episode manifest.
2. Preserve the official policy, observations, prompts, and termination rules, and complete a real R2R single episode followed by staged evaluation.
3. Report normal completions, technical errors, missing episodes, and retries separately; verify planned episode coverage after deduplication.
4. Record SR, SPL, and other metrics with complete evidence and protocol limitations. Mark missing metrics as "not measured" instead of entering 0.

Real R2R evaluations of one, 20, 200, and all 1,839 episodes are now complete; see the [baseline measurement record](experiments/2026-09-16_r2r_baseline.md).
The full run had 1,035 successful and 804 failed episodes, and took approximately 6.54 hours on two GPUs. The original manifest, configuration identity,
per-episode records, exit codes, and independent audit results are preserved. The eight accepted demonstration videos come from the fixed 20-episode stage;
their case proportions do not represent full-benchmark performance. Public diagnostics, framework tests, and scores reported by the authors must continue to be labeled separately.

The current environment supports frozen-model inference, controlled navigation experiments, and three completed DAgger+LoRA rounds on Madar. The JEPA stop-verifier result is a measured null under its tested design. Only val_unseen annotations and the 11 required scenes are available; independent evaluation, multi-seed training and broader JEPA uses remain unvalidated.

## MP3D Access Progress

The team has received an official access response. The 11 validation scenes and their original navmeshes have been downloaded and checked, and acceptance checks passed for all 1,839 official starting poses.
The official access script and download-source records are kept in the local private runtime area. The public repository contains only reusable wrapper tools and sanitized validation and experiment summaries.

## Failure diagnosis (2026-09-17)

All 804 navigation failures have been classified by termination and goal-entry history, with an independent CPU recheck of every recorded step. Sustained low-motion forward attempts occur in 99 failures, including all 82 step-limit cases, and in 8 successes. Seven selected failures and one success control received visual review; semantic labels are not extrapolated to the full set. See the [full analysis](experiments/2026-09-17_failure_analysis.md), [case review](experiments/2026-09-17_failure_case_review.md), and [interactive bilingual atlas](dashboard/README.md). These are observed associations and proposed experiments; no new method gain has been measured.
