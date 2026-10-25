# Worklog: offline LangMap integration

English | [简体中文](2026-10-15-langmap-integration.zh-CN.md)

- Author: Codex implementation; team owner display name pending.
- Date / time zone: 2026-10-15, Asia/Dubai.
- Workstream: [LangMap integration](../workstreams/langmap_integration/README.md).
- Branch: `LangMap-Integration`, based on `main` / `80227d8`.
- Status: offline phase complete; runtime phase pending assets/environment.
- Review status: draft; reviewer and date pending.

## Changes

Added `LangMapDataset`, registered `dataset=langmap`, and provided
`scripts/check_langmap.py`. Pinned official code/data, preserved upstream
exclusions, and added a checksum-guarded loader comparison harness. Downloads
and raw reports remain in ignored local storage. Existing StreamVLN/G1 code
and the unscored Habitat backend were not modified.

## Evidence

| Check actually run | Result |
| --- | --- |
| Official GitHub source, dataset metadata and pinned annotation download | 36 files, 2,793,985 compressed bytes |
| Local full single-goal preflight | 9,420 raw, 106 official exclusions, 9,314 loaded; no other skipped tasks |
| Per-level loaded counts | object 1,460; room 2,289; region 2,687; instance 2,878 |
| Official class parity, concise descriptions | Passed on 9,314 tasks |
| Official class parity, detailed descriptions | Passed on 9,314 tasks |
| Sequence inventory | 720 episodes counted, not executed or flattened |
| Synthetic LangMap tests | 9 passed on Windows / Python 3.14.7 |
| Existing core regression tests | 13 passed |
| Worktree publication scan | Passed; 166 candidate files, no issues |
| Patch whitespace and local documentation links | Passed |

Parity compares IDs, instructions, scene paths, start positions/rotations,
goal positions/radii, target IDs and levels, using official class logic with
substituted record classes. No Habitat or model execution is involved.
Commands are in the [integration guide](../../integrations/langmap/README.md).
Tests ran outside the sandbox because Python 3.14 temporary-directory access
was denied inside it. The full pinned annotation checksum check also passed.

## Limits and handover

No HM3D scenes, server runtime, geodesic scoring, controller or navigation
results were tested. The expected scene status is missing and runtime status
is not_run. Preserve final-position scoring (<0.25 m geodesic), the Stretch
navmesh and explicit description choice when adding the runtime adapter.
The next task is one-scene sensor/action/start/scoring acceptance. Development
and comparison selections must be separated before prompts or methods are tuned.
