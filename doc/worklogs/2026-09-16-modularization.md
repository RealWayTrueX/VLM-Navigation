# Worklog: Navigation Component Decomposition and Collaboration Directories

English | [简体中文](2026-09-16-modularization.zh-CN.md)

> Historical worklog: The next steps below retain the handover context of this record. See [research status](../research_status.md) for current progress.

- Author: engineering collaboration agent
- Date: 2026-09-16, Australia/Brisbane
- Status: local implementation and acceptance completed; awaiting team review
- Workstream: [Navigation baseline](../workstreams/navigation_baseline/README.md)
- Design: [ADR 0001](../decisions/0001-components-and-publication.md)
- Evidence: [Migration acceptance](../experiments/modular_migration.md)
- Reviewer: to be filled in

## Changes

Created the `src/vln_robot` core contracts and configuration-driven runner, separating data loading, environments, and policies.
Preserved the pinned StreamVLN baseline scripts and version locks; local paths are supplied through private configuration, while data and runtime assets remain in an external directory.
Created documentation navigation, workstreams, experiments, decisions, meetings, papers, and worklog templates, plus a local internal area.
Added commit/push checks and CI; corrected JSON credential detection, local-configuration suffix rules, and the parent-shell activation step after the first installation.

## Validation and limitations

Core tests, confidentiality checks, pinned-baseline engineering tests, and interface comparisons in a real public scene are complete; see the acceptance record for details.
Two-dimensional diagnostics and public-scene closed-loop operation are not labeled as R2R scores. Real robots and other three-dimensional simulators are not integrated at present.
The complete GPU environment reuses the existing independent deployment; all GPU dependencies have not been reinstalled on another clean machine.

## Next steps

- Team members should review the interfaces and documentation and claim other environment/data adapter tasks by workstream.
- The MP3D access blocker has been resolved. The single-episode, 20-episode, 200-episode, and full 1,839-episode runs are complete and independently audited; real GPU tests and generic R2R integration passed. See [additional interface acceptance](../experiments/2026-09-16_generic_runtime_hardening.md).
- Carry out the corresponding publication work after determining the GitHub target repository, member permissions, and project license.
