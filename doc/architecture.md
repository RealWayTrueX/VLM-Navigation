# Architecture and Execution Boundaries

English | [简体中文](architecture.zh-CN.md)

The project separates task loading, environment execution, policies, and result recording into independent components. The core code is in `src/vln_robot`; the common entry point has this form:

```bash
python -m vln_robot run --config <configuration.json> --output-dir <output-directory>
```

Angle brackets indicate placeholders to replace. Refer to the repository configurations and CLI help for JSON fields and runnable examples. This page describes responsibilities; it does not imply that every component combination has passed runtime tests.

After installing the core package, run the repository's two-dimensional diagnostic configuration with a new output directory to preserve evidence from this run:

```bash
python -m vln_robot run --config configs/examples/grid_routes.json --output-dir outputs/grid_routes_diagnostic
```

This is a configuration and command example, not a record of a passed test. See the repository README for initial installation and other entry points, and the [pinned StreamVLN integration guide](../integrations/streamvln/README.md) for formal evaluation.

## Execution Flow

```mermaid
flowchart TD
    A[CLI and JSON configuration] --> B[Run coordinator]
    C[dataset: json / r2r / langmap] -->|Tasks, starts, instructions| B
    B -->|Initialize episode| D[backend: grid / habitat / langmap_habitat]
    D -->|New observation| B
    B -->|Instructions and permitted observations| E[policy: scripted / streamvln]
    E -->|Action| B
    B -->|Execute action| D
    D -->|State and termination information| F[Result recording and metrics]
    B --> F
    G[Legacy formal R2R entry point] -->|Bridge to existing evaluation workflow| H[Existing Habitat and StreamVLN evaluator]
    H --> F
```

The loop in this diagram requires actual action execution followed by a new observation. A configuration file, successful import, or single model output alone does not demonstrate a working closed loop.

## Component Responsibilities

| Component | Responsibility | What to verify |
| --- | --- | --- |
| `dataset=json` | Load tasks in the project's JSON format | Required fields, unique IDs, and task coordinates compatible with the backend |
| `dataset=r2r` | Load R2R-CE tasks | Data version, split, manifest, starting orientation, and scene files |
| `dataset=langmap` | Read single-goal HM3D LangMap annotations | Explicit description length, viewpoint goals, official exclusions |
| `backend=grid` | Execute two-dimensional grid actions and state changes in pure Python | Movement, turns, obstacles, and termination follow the configuration |
| `backend=habitat` | Provide three-dimensional scenes, sensors, and simulated actions | Scene loading, actual rendering, and observation changes after actions |
| `backend=langmap_habitat` | Execute LangMap through a separate Python 3.8 / Habitat-Sim worker | RGB PNG observations, lifecycle, Stretch mesh and per-goal distances; new GPU entry point pending acceptance |
| `policy=scripted` | Follow explicit rules or action sequences | Interpretable behavior suitable for diagnosing interface and environment issues |
| `policy=streamvln` | Invoke the StreamVLN navigation model | Weights and tokenizer, observation preprocessing, history state, and action parsing |
| Run coordinator | Connect components and manage episodes and outputs | Error classification, stopping conditions, output directories, and recovery behavior |

`grid` is a diagnostic environment that actually executes two-dimensional actions; it provides no evidence of three-dimensional navigation performance. `scripted` likewise does not demonstrate language understanding or model decision-making capability.

## Core Interfaces

See [`contracts.py`](../src/vln_robot/contracts.py) for the interface definitions: `Dataset.load()` provides `Episode` objects; `Backend.reset()/step()` produce `Observation` and `Transition` objects; `Policy.reset()/act()` receive tasks and observations and produce `Action` objects.

An `Episode` may contain the starting state and evaluation references. The `Task` passed to a policy contains only the episode ID and instruction, with no scene ID or answer information. Preserve this boundary when adding policies; do not pass the entire Episode to the model for convenience.

### Configuration and Task Paths

`${ENV_VAR}` values in configurations are read from the local environment; missing variables cause an error.
Relative paths in `path`, `paths`, `*_path`, `*_paths`, `*_dir`, and `*_root` under component `options` are resolved against the configuration file's directory. URIs are unchanged.
Logical scene IDs in JSON tasks may be resolved by the backend; a relative `scene_id` containing a path separator or scene file extension is resolved against the task JSON file's directory.
R2R tasks with relative `scene_id` values require an explicit `scenes_root`; relative scene paths must stay within that directory.

LangMap also requires an explicit HM3D validation scene root. Its offline reader
does not make the generic Habitat backend a scored LangMap environment: the
pinned official evaluator rebuilds a Stretch navmesh, whereas this backend
preserves the distributed mesh. See the [separate integration](../integrations/langmap/README.md).

The new `langmap_habitat` backend uses that separate runtime and exposes only
`rgb_path` sensor observations. Evaluation goals remain in the worker; metrics
and backend state are recorded by the runner but never passed to policies.
Core Python stays 3.9+ and has no native simulator dependency.
Absolute scene paths do not require a root directory. Successful loading does not mean the scene exists or that the formal scoring protocol has been verified.

### Observation and Action Conventions

The generic `Observation.sensors` field is a dictionary. Each policy must specify the fields it accepts. The current StreamVLN adapter requires:

| Field | Meaning |
| --- | --- |
| `rgb` | Actual H×W×3 color observation with dtype uint8 |
| `depth_m` | H×W depth in meters; the adapter normalizes, filters, and preprocesses it in the upstream order |
| `gps`, `compass` | Episode-relative planar position and yaw angle in radians, using Habitat-Lab conventions |
| `height`, `camera_height` | Height difference relative to the starting position and camera mounting height, in meters |
| `intrinsic` | 4×4 camera intrinsic matrix |
| `depth_min_m`, `depth_max_m` | Depth normalization range |
| `forward_step_m`, `turn_angle_deg` | Actual distance and angle of each forward and turning action |

StreamVLN's original instruction template specifies forward movement of 0.25 meters and turns of 15 degrees; the new policy adapter checks these action scales.
Grid uses one-cell forward movement and 90-degree turns, and provides different observations, so it cannot be combined directly with StreamVLN.
Connecting a real robot or another simulator requires the corresponding sensor conversion and action execution implementation; changing component names alone does not implement this.

The observation number from `reset()` must be 0, and each `step()` (including STOP) must increment it by 1. The runner validates this.
The optional `Backend.end_episode(reason)` receives notification when an episode ends. On normal termination, the runner notifies the backend before reading metrics;
it also notifies the backend when its own step limit is reached or the user interrupts the run. Built-in backends retain metrics after termination and reject further actions.

### Recording and Recovery

The generic runner saves `config.json`, `provenance.json`, `events.jsonl`, `episodes.jsonl`, and `summary.json`.
Records include component origins, configuration fingerprints, stable episode seeds, observation summaries, actions, technical exceptions, and coverage.
An optional component `asset_provenance` dictionary or zero-argument method provides asset content identities; components without it are explicitly marked `not_reported`.
`component_assets` stores reports at initialization; each episode's `backend_assets` stores scene identities after reset.
Habitat records SHA256 hashes for geometry and the original navmesh; StreamVLN records file hashes in the local model directory and any resolvable vision cache.
The Habitat integration also prevents the simulator from automatically rebuilding its navmesh in memory. A corrupt or missing original mesh, or one incompatible with the agent dimensions, causes an immediate error.
These records identify files on disk, not tensors in memory. Boundaries such as dependencies outside the directory or unresolved remote caches are documented in each item's `scope/status`.
The configuration fingerprint still covers only the configuration; it cannot substitute for data, source code, or asset content identities. Assets should remain unchanged during a run.
The current generic runner executes sequentially and refuses to reuse an output directory. It does not yet provide multi-GPU scheduling or checkpoint-based resumption; the pinned baseline entry point retains the existing multi-GPU and recovery implementation.
By default, a technical error may be followed by the next episode. GPU model examples enable `fail_fast`, so a technical error stops the diagnostic run.
A user interruption preserves completed records, marks the current episode and summary as `interrupted`, closes resources, and exits with code 130.
An interrupted episode is counted as neither a technical error nor a navigation failure. This does not imply support for resuming runs.

## Formal Benchmarks and the Bridge

Formal R2R-CE evaluation retains the bridge to the existing entry point. The new interfaces can only be described as equivalent to the existing evaluation protocol after comparing task manifests, observations, prompts, action parsing, randomness, and scoring rules. A common CLI does not imply a common experimental protocol.

The StreamVLN evaluation entry point constructs and passes RGB, depth, poses derived from GPS/compass, and camera intrinsics.
However, the pinned model's current `encode_rgbd` visual feature computation uses only RGB; depth, pose, and intrinsics
do not enter that function's actual computation path. An input signature does not demonstrate geometric fusion. Recheck this when replacing the model.
Goals, reference paths, and oracle information are used only for task management or evaluation and must not be added to policy inputs.

The current StreamVLN policy reuses preprocessing helpers from the upstream evaluator, so constructing the policy still requires the full Habitat runtime.
It also modifies the process's upstream module search path and offline environment settings, making a dedicated worker process appropriate.
An independent inference helper layer must be extracted before removing the Habitat dependency or mixing different upstream versions within one process.

When changing a backend, sensors, episode step limit, or action rules, document the changes in an [experiment record](experiments/TEMPLATE.md). Record choices that affect long-term interfaces separately in a [design decision](decisions/TEMPLATE.md).
