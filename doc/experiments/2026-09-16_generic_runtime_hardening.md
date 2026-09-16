# Additional Acceptance Checks for the Generic Runtime

English | [简体中文](2026-09-16_generic_runtime_hardening.zh-CN.md)

- Date: 2026-09-16, Australia/Brisbane.
- Type: diagnostic; this report does not provide R2R benchmark scores.
- Status: CPU checks, tests rerun on the actual Habitat GPU environment, and a diagnostic R2R episode through the generic entry point all passed.
- Design contract: [Architecture](../architecture.md).
- Evidence paths under `outputs/` refer to the external, controlled runtime directory; they are not artifacts included in this public repository.

## Changes

1. Relative R2R scene paths require an explicit root directory, use that fixed resolution base, and reject paths escaping it. Original starting positions, orientations, and reference fields are preserved.
2. Observation numbering starts at 0 on reset and increments by 1 for every action, including STOP. Violations of this contract produce an explicit error.
3. Interruptions are recorded separately from technical errors. Completed JSONL records and the coverage summary are preserved, and the CLI exits with code 130.
   The optional `end_episode(reason)` hook notifies the backend of the runner's step limit or an interruption. A failed reset no longer exposes the previous episode's state.
4. On-disk content identities are recorded for scenes, navmeshes, the model, and the tokenizer, including shards in subdirectories referenced by weight indexes.
   Plugins that do not provide an asset report are explicitly marked `not_reported`; the configuration fingerprint still covers configuration only.
5. The generic Habitat backend uses a subclass for its simulator instance to prevent automatic navmesh recomputation, keeping the mesh actually used consistent with the recorded identity.

These changes are confined to the generic interfaces. They did not change the formal evaluator that was running at the time, its launcher wrapper, model, scenes, or run fingerprint.

## Existing Evidence

| Check | Result | Evidence in the external runtime directory, unless a repository test is named |
| --- | --- | --- |
| Repository tests | 81 passed out of 84; 3 tests requiring an actual GPU were skipped | `outputs/r2r_deployment_20260916/repository_tests_generic_final.log` |
| Asset and backend tests after adding support for indexed shards | All 8 passed | `outputs/r2r_deployment_20260916/asset_tests_final.log` |
| Actual SIGINT interruption | Completed records preserved, summary generated, exit code 130; included in the repository tests | `tests/test_runner_lifecycle.py` |
| Grid CLI after the changes | 2/2 completed, zero technical errors or interruptions; `benchmark=false` | `outputs/generic_grid_hardened_20260916/` |
| CPU hashing of the actual model files | All 13 checkpoint files and 3 SigLIP files matched the existing formal baseline run identity; no network connection or model loading | `outputs/r2r_deployment_20260916/generic_asset_provenance.json` |
| Navmesh recomputation guard with the installed Habitat 0.2.4 | Both the unloaded-mesh branch and the incompatible-mesh-dimensions branch triggered the guard; no Simulator was created and no GPU was used | `outputs/r2r_deployment_20260916/generic_navmesh_guard_verification.json` |

The directory used for model hash verification had a flat layout. The subsequently added handling of indexed shards was verified separately by targeted tests.
On-disk file hashes do not prove the identity of in-memory tensors and do not constitute an atomic snapshot of the whole directory. Assets should remain unchanged during a run.
The current policy still requires the complete StreamVLN/Habitat runtime and changes process-wide import paths and offline settings; a dedicated worker process is recommended.

## Actual GPU Acceptance Checks in This Round

- All 4 Habitat adapter tests passed: 1 import-boundary test and 3 tests using an actual GPU. They took 4.886 s.
- For 13 observations compared with the pinned Habitat-Lab reference, the maximum absolute differences in RGB, normalized depth, GPS, and compass were all 0.
- `R2RDataset → HabitatBackend → StreamVLNPolicy` completed episode 1460 in 65 steps, ending with STOP.
  It made 17 model calls, with no technical errors or invalid outputs. Episode time was 13.211 s; total run time was 32.852 s, including loading and asset hashing.
- Physical GPU 1 / NVIDIA EGL was verified. The original navmesh identity was recorded and the in-memory recomputation guard was enabled. All 16 model and vision asset hashes matched the formal baseline run's integrity records.

Evidence is stored at `outputs/r2r_deployment_20260916/generic_habitat_final_acceptance.log`,
`outputs/generic_habitat_final_acceptance_20260916/comparison.json`,
`outputs/generic_r2r_one_final_20260916/`, and `outputs/r2r_deployment_20260916/final_checks_summary.json`
in the external runtime directory.

This entry point remains `benchmark=false` and does not compute benchmark task scores. Its seed rule uses the generic runner's stable episode ID.
For this episode, the seed was 438145894, which differs from the fixed baseline's seed derived from its canonical episode key. The 65 steps here and the formal single-episode run's 56 steps therefore cannot establish migration equivalence under the same protocol or be interpreted directly as a performance regression.
The connection of the actual R2R components has been verified. Formal benchmark scoring, recovery across multiple GPUs, and full protocol equivalence remain future migration work. Benchmark scores come from the [fixed baseline](2026-09-16_r2r_baseline.md).
