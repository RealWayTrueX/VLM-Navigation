# LangMap through the project runner

English | [简体中文](RUNTIME.zh-CN.md)

The pipeline is now `LangMapDataset` → `LangMapHabitatBackend` → the existing
runner and `ScriptedPolicy`. It requires no navigation model. The project entry
point completed the four-task action diagnostic and six-task distance audit on
an H200 with no technical errors; full official scoring equivalence remains
unverified. CPU integration tests use an explicitly synthetic worker. The earlier
standalone scene check is separate evidence.

## Architecture and observations

The core interpreter remains Python 3.9+. The optional backend starts the
explicitly configured native Python 3.8 executable, running Habitat-Sim 0.1.7 in
a persistent subprocess. A local newline-JSON channel carries reset, action,
end-episode and metrics requests; renderer logs go to a separate file. Native
imports do not occur in the core process. The worker removes inherited Python
module/home overrides to avoid mixing interpreter installations.

Policies receive the standard `Task` (ID and instruction) and
`Observation.sensors['rgb_path']`, a raw RGB PNG path. No goal positions,
reference distances or metric responses enter observations. A policy wishing
to consume arrays can decode the PNG itself. The existing StreamVLN RGB-D
policy needs its own adaptation for this sensor interface.

The backend rebuilds a Stretch navmesh in memory, preserves raw starting poses,
and applies 0.25 m forward / 30-degree turns. STOP consumes one project action
but executes no additional simulator movement. The runner's independent step
limit is forwarded through `end_episode` without an extra action.

## Public data preparation

The official example includes scene `00861-GLAQ4DNUx5U` and its matching
geometry, original navmesh and semantic assets. It overlaps 226 LangMap tasks:
40 object, 58 room, 71 region and 57 instance tasks. Full dataset access is not
a prerequisite for this publicly published pilot. The official academic-use
terms still apply. This scene is development/acceptance data, not a held-out
comparison after tuning.

```bash
python scripts/prepare_langmap_example.py --runtime-root /path/to/external/runtime
```

The standard-library script supports Python 3.8+, pins the official example
commit and LangMap annotation revision, verifies checksums, extracts only the
selected scene, and preserves conflicting existing files. Runtime data stays
outside the code repository. Previously prepared data is reusable.

## Validate and run

Use a core Python 3.9+ interpreter; a personal Miniconda installation is supported.
The Slurm template invokes absolute interpreter paths and does not require the
site Miniconda module.
The native environment is expected at `envs/langmap-sim/bin/python` under the
runtime root; change `backend.options.python_path` for a different prefix.

```bash
export VLN_CORE_PYTHON="$(command -v python)"
export VLN_LANGMAP_RUNTIME_ROOT=/path/to/external/runtime
export VLN_LANGMAP_GL_PRELOAD="/lib64/libGLdispatch.so.0 /lib64/libGLX.so.0 /lib64/libOpenGL.so.0 /lib64/libEGL.so.1 /lib64/libGL.so.1 /lib64/libEGL_nvidia.so.0"
export VLN_LANGMAP_EGL_VENDOR_JSON=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export VLN_LANGMAP_RUN_ID=validate_only
PYTHONPATH=src "$VLN_CORE_PYTHON" -m vln_robot validate --config configs/examples/langmap_public_scripted.json
sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm
```

To select a personal Miniconda base Python explicitly, set
`export VLN_CORE_PYTHON="$(conda info --base)/bin/python"` and confirm version 3.9+.
Keep the native Python 3.8 environment separate.

Submit from the repository root. The Slurm template uses `--gres=gpu:1` and
sets a fresh run ID from the job ID. Explicit `/lib64` paths are the verified
Linux pilot layout; adapt them for other driver installations. They apply only
to the native worker. Scheduler GPU visibility is preserved.

The example runs four fixed representatives through left, forward, right,
forward, STOP. The backend limit is 500; this diagnostic runner budget is five.
No language understanding or model success claim follows from these actions.

Outputs under `outputs/public_scripted_JOBID` are the usual project
`config.json`, `provenance.json`, `events.jsonl`, `episodes.jsonl`, `summary.json`,
plus `observations/runtime.log` and per-episode raw PNG frames. Existing output
or observation directories are rejected. Use a new run ID to rerun.

## Metrics and distance audit

The backend implements the pinned single-goal final-position scoring:
geodesic distance strictly below 0.25 m counts as success regardless of STOP,
early stop or step limit. `success_with_policy_stop` is reported separately.
SPL uses a recomputed initial distance and measured 3D trajectory length.
An unreachable initial distance gives SPL 0; a successful zero-length task with
zero initial distance gives SPL 1. Annotation `min_dist` is not a denominator.

Distances mirror Habitat-Lab 0.1.7: query each goal separately using
`MultiGoalShortestPath` with one endpoint, then take the minimum finite distance.
The initial grouped-goal query is also recorded as an audit column. All records
stay `benchmark=false`; full official protocol equivalence remains unverified.

The standalone scene check found six discrepancies between grouped-goal
distances and annotation precomputed values. To inspect them through the new
backend, use the supplied immediate-STOP configuration:

```bash
sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm configs/examples/langmap_public_distance_audit.json
python scripts/audit_langmap_distances.py --annotation "$VLN_LANGMAP_RUNTIME_ROOT/data/LangMap/annotations/00861-GLAQ4DNUx5U.json.gz" --episodes /path/to/run/episodes.jsonl --output /path/to/new/distance_audit.json
```

The offline report preserves technical errors and lists per-goal, grouped-goal
and annotation values separately. It does not infer the discrepancy cause.
Wait for the GPU job to finish and confirm a completed `summary.json` before
generating the report: reading an `episodes.jsonl` that is still being appended
can produce an incomplete audit. The six-task configuration also writes to
`outputs/public_scripted_JOBID`; the directory appears after execution begins.
Use a fresh filename for each offline report.

In the complete six-task audit on 2026-10-15, per-goal and grouped queries agreed
exactly in every case. Runtime distances were 0.143580–10.358922 m shorter than
the annotation values. Query grouping therefore does not explain these six
discrepancies; the source of the precomputed-value differences remains unknown.
See the [runtime record](../../doc/worklogs/2026-10-15-langmap-runtime.md) for values.

Invalid `get_bounds()` telemetry seen in the old standalone script is not used
or reported by this backend. Semantic category conversion, semantic sensors,
multi-goal sequences and model policies remain outside this acceptance.
