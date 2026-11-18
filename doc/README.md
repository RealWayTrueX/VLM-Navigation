# Team Documentation

English | [简体中文](README.zh-CN.md)

This directory contains designs, experiment summaries, and collaboration records suitable for the public repository. Machine configuration, access credentials, raw data, and runtime logs belong in controlled storage; public documents contain only reviewed summaries needed by readers.

## Language conventions

The original filenames are the canonical English versions. Each team document or report has a Simplified Chinese companion named `<stem>.zh-CN.md`, linked below the title. Update both versions together, preserving identical numerical results, evidence references, commands, and statements of uncertainty. The repository's root README and other outward-facing entry documents remain in English.

| Task | Start here |
| --- | --- |
| Reproduce the course report's final system, or find the code of any part of the report | [Reproduction guide](reproduce_final_system.md) |
| Give the 10-minute course presentation | [Slides](presentation/From_Goal_Verification_to_Learning_from_Mistakes.pptx) (PowerPoint, 21 slides with English speaker notes: the 12 slides of the talk, which explain step by step how the verifier built from the proposal failed and how we got to the final system (the explanatory slides of the 9 November progress report, corrected and brought up to date), with the report's figures and one embedded demo video; then eight backup slides and the references) |
| Run the cluster jobs of the CVPR memory study | [CVPR runbook](cvpr_memory_runbook.md) |
| Catch up on the whole project (course report, HPC results, CVPR study) | [Progress page of 17 November](overview/2026-11-17_project_progress.html) (bilingual HTML; download it and open it in a browser): the whole path from the proposal to the final system in 13 steps, where each claim of the report comes from, and the state of both papers. The [page of 7 November](overview/2026-11-07_project_progress.html) is kept as it was |
| Repeat the CVPR study's follow-up run (step 9b) on your own account | [CVPR scripts](../integrations/streamvln/cvpr/README.md) |
| See the decisions and conventions the Claude sessions worked by | [Claude's working memory, snapshot of 7 November](claude_memory/README.md) |
| Present the project and explore failure cases interactively | [Bilingual HTML atlas](dashboard/README.md) |
| Understand all 804 failures and next experiments | [Full failure analysis](experiments/2026-09-17_failure_analysis.md) |
| Compare representative baseline methods and versions | [Baseline context](experiments/2026-09-17_baseline_context.md) |
| Understand components and execution | [Architecture](architecture.md) |
| Check what can be committed | [Public and internal collaboration boundaries](collaboration.md) |
| Pick up work or switch agents | [Project memory and hand-off log](PROJECT_MEMORY.md) |
| Review available evidence and unfinished work | [Research status](research_status.md) |
| Review real R2R baseline progress | [Measured baseline results](experiments/2026-09-16_r2r_baseline.md) |
| Align LangMap integration and HPC acceptance progress | [LangMap experiment record](experiments/2026-10-15_langmap_public_acceptance.md) |
| View accepted navigation recordings and individual results | [8 research demonstrations](demos/2026-09-16/README.md); [final system on R2R-CE, 6 side-by-side videos](demos/2026-11-10_r2r_final_system/README.md); [on RxR-CE, 6 more](demos/2026-11-12_rxr_transfer/README.md) |
| Review the interface decomposition and tests | [Modular migration acceptance](experiments/modular_migration.md) |
| Claim or hand over tasks | [Workstreams](workstreams/README.md) |
| Design experiments and record results | [Experiment directory and template](experiments/README.md) |
| Record important design choices | [Architecture decision records (ADRs)](decisions/README.md) |
| Record meetings and action items | [Meetings](meetings/README.md) |
| Organize papers and reports | [Writing](papers/README.md) |
| Survey memory optimization for frozen VLN policies | [Research surveys](research/README.md) |
| Cite the work actually used | [Baseline references and version scope](papers/references.md) |
| Update individual progress | [Team worklogs](worklogs/README.md) |
| Contribute code or documentation | [Contribution guide](../CONTRIBUTING.md) |
| Handle sensitive material or vulnerabilities | [Security guidance](../SECURITY.md) |
| Check third-party sources and licenses | [Third-party notice](../THIRD_PARTY.md) |

## A new member's first record

1. Read the architecture and research status, and identify whether your task is a diagnostic, engineering maintenance, or a formal benchmark.
2. State the task, owner's display name, and acceptance criteria in the relevant `workstreams/<topic>/README.md`.
3. Create a record from the worklog template; also create an experiment record for comparative experiments.
4. Before submitting, check the evidence, limits of the conclusions, and publication scope, and ask another member to review it.

New documents should have a clear title, current status, and links to related entry points. Fill in template placeholders; label unverified information as “to be verified,” and do not present example commands or expected outcomes as measured results.
