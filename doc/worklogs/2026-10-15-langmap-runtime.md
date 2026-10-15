# Worklog: LangMap in the shared project runner

English | [简体中文](2026-10-15-langmap-runtime.zh-CN.md)

- Date: 2026-10-15, Asia/Dubai.
- Author: Codex implementation; team reviewer pending.
- Branch: `LangMap-Integration`.
- Status: CPU validation, project GPU four-task action diagnostic and six-task distance audit completed; official scoring equivalence pending.
- Scope: integrate the dataset and simulator before adding a model policy.
- Experiment handover: [LM-I1 record](../experiments/2026-10-15_langmap_public_acceptance.md), including fixed protocols, both runs, evidence index and machine-readable results.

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
queries remain an audit column. Project GPU results follow below.

## Project GPU acceptance results

On 2026-10-15, user-supplied shared-runner outputs confirmed that all four fixed
representatives completed with zero technical errors, missing tasks or lifecycle
errors, in about 13.96 seconds. Native asset records identify an H200, NVIDIA
OpenGL 4.6, Python 3.8.20 and an in-memory Stretch navmesh rebuild. Each task
executed left, forward, right, forward, STOP, with path lengths of
0.441645–0.500003 m and unchanged original navmesh files. Scripted success/SPL
values were all zero and say nothing about model navigation quality. Frames
from this new entry point have not been visually reviewed.

The subsequent six-task immediate-STOP job completed every task with zero
technical errors in about 15.70 seconds. The first offline report contained
only five rows and was insufficient for complete acceptance. A regenerated
report contains six rows and no errors, with the pinned annotation SHA-256.
Per-goal and grouped queries agree exactly in all six cases and reproduce the
earlier standalone distances:

| Task suffix | Runtime distance (m, both queries) | Annotation precomputed (m) | Runtime minus annotation (m) |
| --- | ---: | ---: | ---: |
| region_43 | 9.512124 | 10.485580 | -0.973456 |
| room_16 | 13.640861 | 17.915960 | -4.275099 |
| room_33 | 11.770398 | 12.743840 | -0.973442 |
| object_22 | 4.903770 | 5.047350 | -0.143580 |
| object_25 | 4.408732 | 8.674320 | -4.265588 |
| object_29 | 6.248648 | 16.607570 | -10.358922 |

Query grouping therefore does not explain these six discrepancies. The source
of the precomputed-value differences remains unknown. The complete offline
report records episodes SHA-256
`d2e9c73de222e7e531e3cfa5754b5e050ea325afec36394505dae4f2fcdc316f`;
the original six-task episodes file was not supplied in this review, so its hash
and per-episode metrics were not independently recomputed. All runs remain
`benchmark=false`; full official scoring equivalence is unverified.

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
[the runtime guide](../../integrations/langmap/RUNTIME.md). The four-task and
six-task project GPU diagnostics are complete. Next compare the mesh, targets
and scoring protocol against the pinned official evaluation path and establish
the source of the precomputed-distance differences before formal comparable
evaluation. No Qwen, JEPA, training or method gains are part of this phase.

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
