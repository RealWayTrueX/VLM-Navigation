# Navigation Baseline

English | [简体中文](README.zh-CN.md)

> Status note: This plan retains wording from before the baseline was completed. The full 1,839-episode evaluation is now complete; see the [baseline report](../../experiments/2026-09-16_r2r_baseline.md) and [research status](../../research_status.md) for current results.

- Status: in progress; formal R2R evaluation is incomplete.
- Owner: unassigned; enter a team-approved display name.
- Goal: establish a verifiable navigation execution workflow and formal benchmark evidence.
- Scope of this phase: component diagnostics, bridging the existing evaluation, data and protocol checks, and baseline evaluation.
- Non-goals: reporting gains from new methods without a formal baseline; improving scores by changing the task manifest.

## Tasks and acceptance

| Task | Owner | Status | Acceptance criteria |
| --- | --- | --- | --- |
| Two-dimensional diagnostic through the unified interfaces | To be filled in | Measurements to be recorded | Evidence covers configuration, state changes after actions, termination, and outputs |
| Habitat and model integration | To be filled in | Historical entry point has diagnostic evidence; new interfaces await validation | Clearly distinguish historical reuse from measurements through the new interfaces |
| Scene and task preparation | To be filled in | Awaiting scene access conditions | Authorized scenes, navigation files, v1-3 annotations, and the fixed manifest agree |
| Staged formal R2R evaluation | To be filled in | Run not completed | Independent manifests and results for the single-episode, 20-episode, 200-episode, and full runs |
| Result review and reporting | To be filled in | Awaiting formal results | Coverage, error categories, metrics, and conclusion scope agree |

## Handover requirements

Provide the corresponding commit, configuration identifier, experiment record, internal evidence identifiers, known blockers, and next executable task. For a running task, also state who is responsible for monitoring and finalization; keep internal machine information in controlled storage.

## Related records

- [Research status](../../research_status.md)
- [Historical public-scene diagnostic summary](../../experiments/diagnostic_public_loop.md)
- [Experiment template](../../experiments/TEMPLATE.md)
- [Team worklog template](../../worklogs/TEMPLATE.md)
