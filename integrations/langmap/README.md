# LangMap local integration

English | [简体中文](README.zh-CN.md)

Status: single-goal annotations are integrated and checked offline. Habitat
execution, scoring, controllers, and sequential navigation are pending. Work
is on `LangMap-Integration`, branched from `main` at `80227d8`, independently
of the StreamVLN G1 work on `online-debug`.

## Sources and protocol

The [official release](https://github.com/bo-miao/LangMap) was checked on
2026-10-15. [upstream.lock.json](upstream.lock.json) pins code commit
`3f2cd6e37a7f06818f515b480b0e81293a8269af`, dataset revision
`b6683a38d5ed441114cd62bc6426948b3d07a53f`, and source/annotation checksums.
Use this release rather than the earlier arXiv v1 protocol in the team's survey.

| Item | Pinned single-goal implementation |
| --- | --- |
| Dataset | 36 HM3D-Sem validation scenes; existing MP3D scenes cannot substitute |
| Levels | `object`, `room`, `region`, `instance` |
| Coverage | 9,420 source tasks minus 106 upstream exclusions = 9,314 loaded tasks |
| Loaded counts | object 1,460; room 2,289; region 2,687; instance 2,878 |
| Sequences | 720 sequence episodes are counted separately and not loaded |
| Success | Final **geodesic distance < 0.25 m** to the nearest goal viewpoint; use object position when no viewpoints exist |
| Termination | `run.py` scores the final position regardless of STOP, early stop, or step limit |
| Movement | 0.25 m forward, 30-degree turns, 500-step environment limit |
| Camera | 640 × 480 RGB, 120-degree HFOV, height 1.25 m |
| Navmesh | Rebuilt in memory for Stretch: radius 0.17 m, height 1.41 m; full settings in the lock |

The upstream `NavigationGoal.radius=1.0` does **not** define the success
threshold. Incorrect policy-proposed STOP and forced termination will need
separate logging when implementing the proposal's stopping metrics.

The official runtime uses Habitat 0.1.7 / Python 3.8; the existing StreamVLN
runtime uses Habitat 0.2.4. Compatibility has not been tested. The generic
`HabitatBackend` prevents navmesh rebuilding and provides unscored diagnostics,
so it is not currently a LangMap benchmark backend. Build and validate a
separate runtime adapter without changing the R2R baseline environment.

The release also adds PlaNaVid, with a Qwen VLM planner, visual memory and a
Uni-NaVid low-level policy. This is distinct from the proposal's direct frozen
Qwen controller. Its memory is a relevant comparison for later method design.

## Offline use

No Habitat, Torch, models or scenes are needed for annotation validation.
Download only the pinned public annotations into an ignored local directory:

```bash
hf download bo-miao/LangMap --repo-type dataset --revision b6683a38d5ed441114cd62bc6426948b3d07a53f --include "annotations/*" --local-dir .local/langmap/dataset
python scripts/check_langmap.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val --output .local/langmap/preflight.json
```

The report includes per-source hashes, whether selected files match the pinned
release, task coverage, upstream exclusions, skipped/filtered tasks, a portable
selection fingerprint, ordered task IDs, and scene file presence. A new output
path is required each time. Reports and downloaded datasets stay local.

With no scenes, `annotation_status=valid`, `asset_status=missing`, and
`runtime_validation=not_run` is the expected result. No navigation score is
produced. Add `--require-assets` on the server to fail when geometry or semantic
text is missing; even a pass only establishes file presence, not renderability,
semantic conversion, navmesh correctness, or reachability.

Select a pilot scene and the levels relevant to the proposal:

```bash
python scripts/check_langmap.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val --scenes 00800-TEEsavR23oF --levels region instance --description concise --output .local/langmap/pilot.json
```

`--description concise|detailed` is explicit and independent of level filtering.
This intentionally avoids the upstream loader's behavior of switching to detailed
wording whenever at most two navigation levels are selected. `--episode-ids`
selects exact IDs and rejects unavailable tasks. Multi-goal sequences are not
flattened, and no development/comparison split is chosen automatically.

The reader is registered as `dataset=langmap`; constructor options are `path`,
`scenes_root`, `navigation_types`, `description`, `scenes`, and `episode_ids`.
Scene roots can be absent during offline checks. Goal positions and target IDs
remain in `Episode.reference`; policy-facing `Task` contains only ID and
instruction. Missing goal/description references are errors rather than invented
fallback instructions. Upstream pose/no-goal skips are recorded.

## Verification and handover

Synthetic unit tests cover all four instruction templates, description control,
target viewpoints and fallback, exclusions, invalid data, explicit selection,
path containment, component construction, and preflight failure behavior:

```bash
python -m unittest discover -s tests -p test_langmap.py -v
```

For parity checks, obtain the official source separately, check out the pinned
commit, and supply its `VLN_CE/habitat_extensions/task.py`:

```bash
python integrations/langmap/scripts/verify_loader_parity.py --upstream-loader .local/langmap/official/VLN_CE/habitat_extensions/task.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val
python integrations/langmap/scripts/verify_loader_parity.py --upstream-loader .local/langmap/official/VLN_CE/habitat_extensions/task.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val --description detailed
```

The harness checks the official loader hash, then executes its dataset class
with substituted records and registry. Both description variants matched all
9,314 tasks on instructions, scenes, starting poses, goals, target IDs and levels.
This establishes annotation translation parity, not Habitat/scoring equivalence.

Next: obtain authorized HM3D/HM3D-Sem assets for one pilot scene; validate semantic
name conversion, Stretch navmesh, raw starts, RGB and actions in an isolated
runtime; compare geodesic scoring and SPL with the pinned evaluator; then add
model-independent scripted and one-episode controller smoke runs. Freeze separate
development/comparison manifests before tuning prompts or retrieval. Sequential
navigation needs a separate adapter that carries state across subtasks.

See the [workstream](../../doc/workstreams/langmap_integration/README.md) and
[validation worklog](../../doc/worklogs/2026-10-15-langmap-integration.md).

Code context/task exclusions are covered by [the upstream notice](UPSTREAM_LICENSE.txt).
Annotations use CC BY-NC 4.0; HM3D/HM3D-Sem and model assets have separate terms.
Real annotations, scenes, models and raw reports are not bundled in Git.
