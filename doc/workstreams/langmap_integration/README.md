# LangMap integration

English | [简体中文](README.zh-CN.md)

- Status: offline annotation integration completed; runtime integration pending.
- Owner: requesting team member; display name to be confirmed.
- Branch: `LangMap-Integration`, based on `main` / `80227d8`.
- Goal: provide the proposal's fine-grained target benchmark independently of StreamVLN G1 experiments.
- Current scope: official release audit, single-goal reader, local preflight and loader parity.
- Outside this phase: scene downloads, server setup, model integration, measured navigation gains and sequential evaluation.
- Review status: draft; team reviewer and date pending.

| Task | Status | Acceptance |
| --- | --- | --- |
| Pin release and protocol | Complete | Code/data revisions, hashes, exclusions and scoring settings recorded |
| Read single-goal tasks | Complete | All 9,314 tasks match official translation for concise and detailed descriptions |
| Local preflight | Complete | Explicit selection, coverage, source identity, missing assets, no invented navigation scores |
| Pilot HM3D scene | Pending assets | Semantic conversion, Stretch navmesh, starts, sensors and actions checked |
| Scoring integration | Pending runtime | Geodesic goal distance and SPL agree with pinned evaluator; termination reasons retained |
| Proposal comparisons | Pending controller/modules | Same frozen Qwen controller and current + two historical images across all four configurations |
| Multi-goal sequences | Deferred | Preserve state and ordered subtasks; never silently flatten sequences |

The current generic Habitat backend is unscored and prevents navmesh rebuilding;
it cannot reproduce the official Stretch protocol without a separate adapter.
Keep the StreamVLN runtime and G1 patch unchanged while implementing that adapter.

The official 2026-10 release includes PlaNaVid and changes evaluation details
relative to the older survey. Use the pinned release for reproducibility.

Handover: [integration commands and protocol](../../../integrations/langmap/README.md),
[validation evidence](../../worklogs/2026-10-15-langmap-integration.md).
Next executable task is a one-scene runtime acceptance after authorized
HM3D/HM3D-Sem assets and a server environment are available. Freeze separate
development/comparison manifests before method tuning.
