# Worklog: LangMap in the shared project runner

English | [简体中文](2026-10-15-langmap-runtime.zh-CN.md)

- Date: 2026-10-15, Asia/Dubai.
- Author: Codex implementation; team reviewer pending.
- Branch: `LangMap-Integration`.
- Status: implementation and CPU validation; new project GPU entry point pending acceptance.
- Scope: integrate the dataset and simulator before adding a model policy.

## Evidence already available

The user's standalone HPC scene acceptance passed on the official public scene
`00861-GLAQ4DNUx5U`: 226/226 navigable raw starts and reachable tasks, four fixed
representatives, 30-degree turns and bounded forward movement. Raw pose error
on representatives was below 4e-7 m. Two supplied instance frames were visually
reviewed; the other representative images were not reviewed. Original navmesh
bytes were unchanged. This is not evidence of the newly registered backend.

The old standalone summary contained invalid navmesh bounds and six differences
between grouped-goal and annotation precomputed distances. No discrepancy cause
was established. Bounds are omitted from the new backend; canonical distances
follow the pinned evaluator's per-goal Habitat-Lab 0.1.7 queries, and grouped
queries remain an audit column. The six-task GPU audit is pending.

## Implementation

- Added `backend=langmap_habitat`, connecting the existing CLI/runner/policy
  contracts to a Python 3.8 native worker; core Python stays 3.9+.
- Retained raw RGB PNG observations, per-episode logs/metrics and native asset
  identities. Goal data and backend metrics never enter policy observations.
- Added the verified public-example downloader, four-task scripted config,
  six-task distance config, offline audit tool and generic Slurm template.
- Kept existing StreamVLN and R2R runtime code unchanged.

## Validation and handover

CPU tests exercise a real subprocess with a synthetic worker, error/timeout
handling, STOP and truncation, observation privacy, the full shared-runner
flow, scoring boundaries, verified downloads and selective extraction.
The native worker is syntax-checked for Python 3.8. These checks do not execute
Habitat or establish official scoring equivalence.

Actual local checks: 20 LangMap reader/runtime/tool tests, 13 existing core
regressions and one optional-import boundary test passed (34 total); three
real Habitat tests were skipped because this machine has no opted-in runtime.
Slurm/Python 3.8 syntax and documentation links passed. The worktree publication
scan passed on 180 candidate files. Tests used the host environment because of
Windows sandbox temporary-directory restrictions.

Run commands and the output contract are in
[the runtime guide](../../integrations/langmap/RUNTIME.md). Next run the new
four-task configuration on the prepared GPU environment, then the six-task
distance audit. No Qwen, JEPA, training or method gains are part of this phase.

## CI follow-up

Run `38724994900` on `4ab4633` passed Python 3.12 installation, unit tests,
dashboard and staged publication checks, then failed the history scan.
Python 3.9 was cancelled by matrix fail-fast. The earlier `7a698a1` run failed
at the same history step. History includes all fetched refs; six G1 videos on
`online-debug` were already reviewed there but absent from this branch's older
checker registry. Synced only those existing exact path/size/SHA-256 entries;
history scope and general binary/credential rules are unchanged. Nine publication
tests passed, including a new case for an approved video on another branch that
also rejects a later one-byte replacement. Remote CI is rerun after the fix.
