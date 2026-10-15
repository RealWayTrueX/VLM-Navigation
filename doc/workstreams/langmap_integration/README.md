# LangMap integration

English | [简体中文](README.zh-CN.md)

- Status: reader and project backend implemented; CPU integration passed; new project GPU acceptance pending.
- Owner: requesting team member; display name to be confirmed.
- Branch: `LangMap-Integration`, based on `main` / `80227d8`.
- Goal: provide the proposal's fine-grained target benchmark independently of StreamVLN G1 experiments.
- Current scope: release audit, reader, public example, separate native backend, scripted project run and scoring checks.
- Outside this phase: model integration, measured navigation gains and sequential evaluation.
- Review status: draft; team reviewer and date pending.

| Task | Status | Acceptance |
| --- | --- | --- |
| Pin release and protocol | Complete | Code/data revisions, hashes, exclusions and scoring settings recorded |
| Read single-goal tasks | Complete | All 9,314 tasks match official translation for concise and detailed descriptions |
| Local preflight | Complete | Explicit selection, coverage, source identity, missing assets, no invented navigation scores |
| Pilot HM3D scene | Standalone acceptance passed | 226 starts and goals checked, four representatives; semantic sensors not checked |
| Shared project runner | Implemented; CPU fixture tests passed | Registered backend and scripted policy run through the normal CLI; native GPU acceptance next |
| Scoring integration | Implemented; GPU comparison pending | Per-goal distance, final-position/STOP endpoints and SPL tested on CPU; six-task audit supplied |
| Proposal comparisons | Pending controller/modules | Same frozen Qwen controller and current + two historical images across all four configurations |
| Multi-goal sequences | Deferred | Preserve state and ordered subtasks; never silently flatten sequences |

The current generic Habitat backend is unscored and prevents navmesh rebuilding;
it cannot reproduce the official Stretch protocol without a separate adapter.
The new adapter is implemented as `langmap_habitat`; the StreamVLN runtime and G1 patch are unchanged.

The official 2026-10 release includes PlaNaVid and changes evaluation details
relative to the older survey. Use the pinned release for reproducibility.

Handover: [integration commands and protocol](../../../integrations/langmap/README.md),
[offline evidence](../../worklogs/2026-10-15-langmap-integration.md),
[runtime implementation](../../worklogs/2026-10-15-langmap-runtime.md).
Next executable task is the shared project's scripted run on the prepared
public scene, followed by the six-task distance audit. Freeze separate
development/comparison manifests before method tuning.
