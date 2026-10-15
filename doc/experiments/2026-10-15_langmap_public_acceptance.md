# Experiment: LangMap project integration and public-scene GPU acceptance

English | [简体中文](2026-10-15_langmap_public_acceptance.zh-CN.md)

## Identity and status

- Date: 2026-10-15, Asia/Dubai.
- Experiment ID: `LM-I1`; separate runs: `LM-I1-action`, `LM-I1-distance`.
- Branch: `LangMap-Integration`.
- Execution: project member submitting jobs on Madar HPC; documentation and source checks: Codex.
- Category: `diagnostic`, `modified_config`; all outputs remain `benchmark=false`, `synthetic=false`.
- Status: **four-task action diagnostic and six-task distance audit complete; official scoring equivalence pending.**
- Review status: draft; team reviewer and review date not assigned.
- Record timing: configurations were fixed before execution; this record was written after receiving artifacts and is not a statistical preregistration.
- Structure reference: the [G1 experiment record](https://github.com/RealWayTrueX/VLM-Navigation/blob/c312f83/doc/experiments/2026-10-10_g1_memory_probe.md) on `online-debug` at `c312f83`. Its implementation and scores were not migrated to this branch.
- Context: [integration worklog](../worklogs/2026-10-15-langmap-runtime.md), [runtime guide](../../integrations/langmap/RUNTIME.md).

## Questions and protocol fixed before execution

**Question 1:** Can LangMap tasks complete real-scene observations, actions, STOP
and result recording through the shared project entry point?

`LangMapDataset → LangMapHabitatBackend → runner → ScriptedPolicy` runs on the
public scene `00861-GLAQ4DNUx5U`. The [four-task configuration](../../configs/examples/langmap_public_scripted.json)
selects the `_0` instance, region, room and object tasks. Each executes
`left, forward, right, forward, stop`. Acceptance requires all four to finish
without technical errors; initialization, rendering, action or recording
failures count as integration problems. Navigation success is not a pass criterion.

**Question 2:** Do the six previously observed distance discrepancies arise
from per-goal versus grouped-goal queries?

The [distance configuration](../../configs/examples/langmap_public_distance_audit.json)
selects `region_43`, `room_16`, `room_33`, `object_22`, `object_25` and `object_29`,
each executing immediate STOP. Compare both queries at the same start on the
same runtime mesh, with the minimum annotation `min_dist` as a separate column.
This is a targeted diagnostic selection based on previously observed discrepancies.
A query difference would identify query organization as a factor to investigate;
agreement only rules it out as an explanation for these samples.

| Protocol item | Fixed setting |
| --- | --- |
| Data version | Annotation revision `b6683a38d5ed441114cd62bc6426948b3d07a53f`; single-scene, single-goal tasks; concise descriptions |
| Scene assets | Official public HM3D v0.2 example; geometry, navmesh and semantic assets prepared; only RGB used here |
| Observations | 480 × 640 RGB PNG, HFOV 120°, camera height 1.25 m; policy receives instructions and `rgb_path` only |
| Actions | Forward 0.25 m, turns 30°; STOP counts as one step without movement |
| Mesh | In-memory Stretch rebuild: radius 0.17, height 1.41, max climb 0.10, cell height 0.05 m, max slope 45° |
| Starts | Preserve annotation positions and quaternions without snapping |
| Step limits | Backend 500; action runner 5; distance runner 1 |
| Seeds | Base `20261015`; per episode, first four SHA-256 bytes of compact UTF-8 JSON `[base_seed, episode_id]`, big-endian |
| Metrics | Nearest-goal geodesic distance strictly below 0.25 m; score final position; SPL uses runtime initial distance and measured 3D path length |
| Modifications | Fixed single-scene subsets, scripted policy and short budgets; no navigation model, retrieval, verifier or training |

The two questions use separate configurations and output directories, not a
paired comparison of method performance.

## Reproducible setup

### Code, environment and identities

- Local reference commit: `22c1fe237e5512d9422207a297dc8da752db148b`; runtime introduced in `4ab4633`.
  Dataset, backend, policy and worker source hashes agree across both uploaded
  summaries and match local reference source bytes. The complete HPC Git
  commit was not supplied; this does not attest the entire checkout.
- Pinned upstream evaluator: `3f2cd6e37a7f06818f515b480b0e81293a8269af`.
- Native environment: Python 3.8.20, Habitat-Sim 0.1.7. Prior installation records
  specify NumPy 1.23.5; uploaded summaries do not independently report its version.
- Core environment: Python 3.9+ from the user's personal Miniconda; its exact
  version is absent from the supplied artifacts.
- Hardware: NVIDIA H200. Action-episode asset records report OpenGL 4.6.0 and driver 580.95.05.
- Graphics workaround: inject the system GLdispatch, GLX, OpenGL, EGL, GL and
  NVIDIA EGL libraries and vendor JSON into the native worker only, using the
  previously verified EGL configuration.
- Resolved configuration fingerprints:
  `42c6a31db78b7d7696d889dc979759043296694f40e5a60eb417c99def469cca`
  and `9d41b9fb6de22ca1cc66cad15a3a9f45c2788b2158ce324b6a323d957d887e34`.
  They include expanded environment settings and may differ on another machine.
  Full configuration-source, component, task-content and evidence hashes are
  in the [machine-readable summary](../analysis/langmap_public_acceptance_2026-10-15.json).

### Submission and offline analysis

Prepare the scene and native environment, then run from the repository root.
These reproduction commands use placeholder paths; personal Miniconda base
Python must be version 3.9+.

```bash
export VLN_CORE_PYTHON="$(conda info --base)/bin/python"
export VLN_LANGMAP_RUNTIME_ROOT=/path/to/external/runtime
export VLN_LANGMAP_GL_PRELOAD="/lib64/libGLdispatch.so.0 /lib64/libGLX.so.0 /lib64/libOpenGL.so.0 /lib64/libEGL.so.1 /lib64/libGL.so.1 /lib64/libEGL_nvidia.so.0"
export VLN_LANGMAP_EGL_VENDOR_JSON=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export VLN_LANGMAP_RUN_ID=validate_only

PYTHONPATH=src "$VLN_CORE_PYTHON" -m vln_robot validate \
  --config configs/examples/langmap_public_scripted.json

sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm \
  configs/examples/langmap_public_scripted.json

sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm \
  configs/examples/langmap_public_distance_audit.json
```

Both jobs request `--partition=gpu --gres=gpu:1`, 8 CPUs, 32 GB RAM and 15 minutes.
Each writes to `outputs/public_scripted_<JOB_ID>` under the external runtime
root; the directory does not appear while queued. Once the distance summary
reports completed, 6/6, generate an offline report:

```bash
AUDIT_DIR="$VLN_LANGMAP_RUNTIME_ROOT/outputs/public_scripted_<DISTANCE_JOB_ID>"
"$VLN_CORE_PYTHON" scripts/audit_langmap_distances.py \
  --annotation "$VLN_LANGMAP_RUNTIME_ROOT/data/LangMap/annotations/00861-GLAQ4DNUx5U.json.gz" \
  --episodes "$AUDIT_DIR/episodes.jsonl" \
  --output "$AUDIT_DIR/distance_audit_new.json"
```

The offline tool refuses existing report files. `validate` checks configuration
and data only; it does not replace GPU execution.

### Raw evidence index

| Evidence ID | Supplied artifact | Purpose |
| --- | --- | --- |
| `LM-I1-E01` | Action-job stdout | Configuration validation and final runner summary |
| `LM-I1-E02` | Action summary | Completion, coverage, timing and component identity |
| `LM-I1-E03` | Action episodes, four rows | Actions, termination, distances, path lengths and native asset identity |
| `LM-I1-E04` | Distance summary | Six-task coverage and completion |
| `LM-I1-E05` | Initial distance audit, five rows | Retain incomplete analysis; excluded from complete six-task conclusions |
| `LM-I1-E06` | Regenerated distance audit, six rows | Complete distance comparisons below |

Raw files and source mappings were archived locally in Git-ignored evidence
storage. The public summary contains necessary metrics, evidence IDs and hashes
only. **The original six-task episodes, project-run PNGs and native runtime.log
have not been supplied.** The episodes hash in `E06` is a reported identity,
not independently recomputed from the original file.

## Results and coverage

| Run | Planned | Attempted | Completed | Technical errors | Missing | Interrupted | Runner elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LM-I1-action` | 4 | 4 | 4 | 0 | 0 | 0 | 13.9575 s |
| `LM-I1-distance` | 6 | 6 | 6 | 0 | 0 | 0 | 15.6981 s |

Both summaries report `status=completed`, `coverage=1.0` and
`lifecycle_errors=[]`. GPU retry history was not reported; the offline audit
was regenerated once. Times quote `summary.elapsed_seconds`, exclude queue
time, and are not model throughput or GPU kernel timings. Peak GPU memory was
not measured. Samples are not randomly selected; no population SR estimate or
confidence interval is reported.

### Four-task action diagnostic

| Task suffix | Initial geodesic (m) | Final geodesic (m) | Measured path (m) | Termination |
| --- | ---: | ---: | ---: | --- |
| instance_0 | 8.127076 | 7.867183 | 0.441645 | STOP, step 5 |
| region_0 | 9.742013 | 10.051354 | 0.500003 | STOP, step 5 |
| room_0 | 13.911037 | 13.674946 | 0.500003 | STOP, step 5 |
| object_0 | 10.693901 | 10.880449 | 0.500003 | STOP, step 5 |

All four records contain the prescribed action sequence and report unchanged
original navmesh files. Success/SPL are zero for all four: the short scripted
endpoints did not enter the success region, which does not measure a model.
Summary `worker_not_started` is the pre-start asset snapshot; per-episode
`backend_assets.status=recorded` and native renderer identities establish execution.

### Six-task distance audit

| Task suffix | Per-goal query (m) | Grouped query (m) | Annotation precomputed (m) | Per-goal minus annotation (m) |
| --- | ---: | ---: | ---: | ---: |
| region_43 | 9.512124 | 9.512124 | 10.485580 | -0.973456 |
| room_16 | 13.640861 | 13.640861 | 17.915960 | -4.275099 |
| room_33 | 11.770398 | 11.770398 | 12.743840 | -0.973442 |
| object_22 | 4.903770 | 4.903770 | 5.047350 | -0.143580 |
| object_25 | 4.408732 | 4.408732 | 8.674320 | -4.265588 |
| object_29 | 6.248648 | 6.248648 | 16.607570 | -10.358922 |

`E06` matches all six selected IDs without duplicates. All six
`per_goal_minus_grouped_m` values are zero; runtime distances are shorter than
the precomputed values. The annotation SHA-256 matches the pinned release.
Although `E05` had `errors=[]`, it contained only five rows and omitted
`object_29`; this was insufficient for complete six-task acceptance.
Regeneration yielded six rows; the cause of the initial incomplete report was
not recorded.

## Evidence, conclusions and limitations

**Supported:** the shared project entry point completed a four-task action
chain and six-task distance queries in one real public scene. Execution
evidence covers H200/EGL, the two-interpreter subprocess, STOP and result
recording. Per-goal queries retain all six discrepancies, so query grouping
does not explain them.

**Unresolved:** the source of precomputed-distance differences, full official
scoring equivalence, all 36 scenes, semantic sensors, multi-goal sequences,
and model or method improvements. Annotation-generation meshes, target sets
and software versions are factors to inspect, not established causes.

**Relation to the other member's work:** this experiment provides LangMap
dataset and simulator integration; G1 on `online-debug` tests memory usage in
frozen StreamVLN. Task sets, policies and scoring protocols differ; these small
diagnostics cannot be compared directly to G1 R2R SR/SPL. StreamVLN requires
RGB-D sensor adaptation. The proposal's Qwen/JEPA, retrieval and verification
switches were not exercised here.

| Next step | Owner | Completion condition |
| --- | --- | --- |
| Supply six-task episodes and representative PNGs | LangMap integration member, display name pending | Recompute episodes hash and audit; visually inspect raw observations |
| Check official scoring path and precomputed-distance generation conditions | LangMap integration member | Compare pinned evaluator output on identical mesh, goals and starts; record agreement or an evidence-backed explanation |
| Freeze subsequent evaluation protocol and development-data boundaries | Team decision | Fix manifest, scoring version and independent development/held-out data before model evaluation |

Engineering integration diagnostics are complete. Formal comparable evaluation
still requires the protocol checks above. Annotation `min_dist` remains an
audit column; SPL retains its runtime-recomputed initial-distance denominator.
