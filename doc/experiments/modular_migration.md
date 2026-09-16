# Modular Migration Acceptance

English | [简体中文](modular_migration.zh-CN.md)

> Historical stage record: the acceptance checks below took place before the MP3D scenes were acquired. References in the body to "missing scenes" or "awaiting access materials" describe the state at that time.
> See the [current research status](../research_status.md) for subsequent data preparation and formal baseline progress. This page preserves the original acceptance findings.

- Date: 2026-09-16
- Type: engineering diagnostic, `benchmark=false`
- Status: the checks below are complete; awaiting member review
- Related: [ADR 0001](../decisions/0001-components-and-publication.md), [architecture](../architecture.md)

## Purpose

Verify that the separated data, environment, and policy interfaces work, that navigation behavior in the existing public scene can be compared, and that public code and local assets occupy clearly separated areas.
This work does not assess the merits of a new navigation method.

## Measured Results

| Check | Result | Internal evidence ID |
| --- | --- | --- |
| Standard tests on Python 3.9 / 3.12 | 24 each: 21 passed and 3 real Habitat tests skipped as intended | M01 |
| Explicit real Habitat tests | 3 integration checks passed, including STOP, truncation, movement, and sensor comparisons | M02 |
| Independent Habitat-Lab observation comparison | 13 observations: the initial observation and those after 12 actions; maximum differences were 0 for RGB, normalized depth, GPS, and compass | M02 |
| Grid + JSON | Two episodes followed predefined actions and reached STOP in 5 / 4 steps; another configuration truncated at 6 steps | M03 |
| R2R-format reader | Manually constructed JSON / gzip samples passed loading and combined execution with Grid; no real navigation scores were used | M01 |
| Same-seed comparison of old and new entry points | All 48 actions and all 49 raw RGB frame hashes matched exactly; maximum position difference was 0 meters | M04 |
| Final generic CLI + StreamVLN | The model output STOP after 47 steps, with 12 inference calls and approximately 8.5005 meters traveled; step 32 used 9 input frames | M05 |
| Pinned baseline engineering regression | 11 checks passed; formal R2R preflight still stopped because 11 MP3D scenes were missing | M06 |
| Publication checks | Covered public file candidates, staged content, historical file checking logic, and private-directory exclusions; regression tests cover JSON credentials and force-added local configurations | M07 |
| Code-only export and installation package | Exported from the actual staging area, excluding local configurations, the old deployment entry point, and internal materials; core tests and two Grid runs passed with Python site-packages disabled, and execution after wheel installation passed | M08 |

The final CLI episode had no invalid action outputs or technical exceptions. Synchronized model inference totaled approximately 3.06 seconds; the complete script took approximately 18.39 seconds.
These measurements describe a single short episode in a public scene and cannot estimate full R2R evaluation duration or SR/SPL.

## Randomness and Comparison Scope

The same-seed migration comparison used the original diagnostic seed `20260915`. No STOP occurred within the 48-step limit, matching the original record.
The final generic runner derives a seed from the SHA256 of `[base_seed, episode_id]`; for this run it was `3215963261`.
Removing the absolute scene path from the seed scheme means moving an episode's storage directory does not change its seed.

During migration, an earlier seed scheme included the absolute scene path and produced a record with STOP at 47 steps.
Both that intermediate record and the final run are preserved in full. Their seeds differ, so the change in STOP behavior cannot be interpreted as a model performance improvement caused by migration.

Agreement on one short public-scene episode does not establish equivalence across all scenes, long histories, multi-GPU recovery, or real R2R trajectories.
The new Habitat backend does not calculate R2R success rates; formal experiments continue to use the pinned baseline entry point while awaiting MP3D access materials.

## Verification Entry Points

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
source scripts/activate.sh
VLN_RUN_HABITAT_TESTS=1 CUDA_VISIBLE_DEVICES=1 \
  python -m unittest discover -s tests -p 'test_habitat_adapter.py' -v
python -m unittest discover -s integrations/streamvln/tests -p 'test_*.py' -v
python scripts/check_publication.py
```

Explicit Habitat tests also require the raw observation files saved during the initial deployment. Core tests after an ordinary member clone do not depend on those files.
See the [repository README](../../README.md) for commands to rerun the real model. Use a different output directory to avoid overwriting existing runs.
The local internal index maps evidence IDs to raw logs and artifacts; the public repository contains only this summary.
