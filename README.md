# VLM Robot

Composable visual-language navigation research tools for team collaboration.
Datasets, environments, and policies have separate interfaces; the core runner
requires neither a GPU nor Habitat nor a particular dataset.

Available components include JSON / R2R annotation readers, Grid / Habitat
backends, and Scripted / StreamVLN policies. Custom implementations can be
loaded through `module:Class`. Real robots, Isaac Sim, and other backends still
require their own adapters.

## Course project: final system

This repository holds the code and experiment records of the COSC 794 course
project report *From Goal Verification to Learning from Mistakes: Improving a
Video Vision-Language Model as a Navigation Agent* (December 2026). The report
fine-tunes the released StreamVLN navigator with LoRA on an expert's corrections
of its own mistakes, collected in three DAgger rounds in training houses only,
and adds three run-time modules (a probe stop gate, a collision recovery and a
mirror ensemble). Results on all 1,839 R2R-CE val-unseen episodes, on one NVIDIA
H200, each system compared episode by episode with the released navigator:

| System | SR | SPL | OSR | ΔSR [95% CI] |
| --- | ---: | ---: | ---: | --- |
| Released StreamVLN (baseline) | 56.39 | 50.14 | 63.84 | — |
| Released StreamVLN + three run-time modules | 59.87 | 52.31 | 68.62 | +3.48 [+1.58, +5.28] |
| Fine-tuned, three DAgger rounds (**final system**) | 64.98 | 58.70 | 72.87 | +8.59 [+5.98, +11.04] |
| Final system + three run-time modules | 67.05 | 59.50 | 75.80 | +10.66 [+7.99, +13.21] |

The final system is the fine-tuned navigator alone: the modules add 2.07 points
to it (CI [0.00, +4.03]), which does not pass the report's rule for an
improvement. On RxR-CE val-unseen (3,570 English episodes, used in none of our
choices) the final system gains 1.34 points (CI [−0.50, +3.25]).

- [Reproduction guide](doc/reproduce_final_system.md): where each part of the
  report lives in the code, and the commands that produce the final system.
- Side-by-side videos of the released navigator, the final system and the final
  system with the modules: [six R2R-CE episodes](doc/demos/2026-11-10_r2r_final_system/README.md)
  and [six RxR-CE episodes](doc/demos/2026-11-12_rxr_transfer/README.md).
- [Experiment records](doc/experiments/README.md), [research status](doc/research_status.md)
  and the [progress page of 17 November](doc/overview/2026-11-17_project_progress.html),
  which traces each claim of the report to its experiment.
- [Slides of the course talk](doc/presentation/From_Goal_Verification_to_Learning_from_Mistakes.pptx).

**Team documentation: [English](doc/README.md) / [Chinese](doc/README.zh-CN.md)** · [Project memory and hand-off log](doc/PROJECT_MEMORY.md) · [Research status](doc/research_status.md) · [Experiment report](doc/experiments/2026-09-16_r2r_baseline.md) · [Demo videos](doc/demos/2026-09-16/README.md) · [Contributing](CONTRIBUTING.md)

**[Reproducing the course report's final system](doc/reproduce_final_system.md)** — where each part of the report lives and the commands that produce it.

**[Project overview (bilingual HTML, 2026-10-12)](doc/overview/2026-10-12_project_overview.html)** — status, G1 results, revised plan, gap reassessment and the server-agent checklist; download the file and open it locally.

**[Interactive bilingual research atlas](doc/dashboard/README.md)** — environment,
model, measured results, versioned baseline comparisons, and all 804 failed
episodes with filters, reviewed videos, and distance curves. Download the HTML
and open it locally; see [failure analysis](doc/experiments/2026-09-17_failure_analysis.md)
for the exact rules and evidence.

Core tests, runs from a code-only export, and comparisons of actions and
observations between the old and new entry points on a public scene have passed
with the same seed. See the [modular migration report](doc/experiments/modular_migration.md)
for the scope of that evidence. Team documents and reports provide separate
English and Chinese versions with language links at the top of each page.

[LangMap integration](integrations/langmap/README.md) provides a pinned reader,
public-example preparation and a model-independent backend for the shared
runner. See the [scripted project entry point](integrations/langmap/RUNTIME.md).
CPU integration tests pass; the new registered backend still needs GPU acceptance.

## Repository layout

| Location | Purpose | Tracked in Git? |
| --- | --- | --- |
| `src/vln_robot/` | Contracts, registry, runner, and environment/dataset/policy adapters | Yes |
| `configs/examples/`, `examples/` | Portable configurations and synthetic diagnostic examples | Yes |
| `integrations/streamvln/` | Pinned baseline scripts, dependency constraints, upstream versions, and patches | Yes |
| `scripts/`, `tests/`, `.github/` | Tools, tests, and CI | Yes |
| `doc/` | Design, team work, experiment summaries, meetings, and paper writing | Yes, after review |
| `doc/demos/` | Reviewed research videos, source notes, and checksums | Only explicitly allowed files |
| `doc/internal/` | Local internal notes and restricted evidence indexes | No; shared access requires controlled storage |
| `.local/`, `configs/local/` | Machine configuration and temporary work | No |
| External runtime directory | Models, scenes, environments, caches, raw logs, and all recordings | No; selected videos are reviewed and copied separately |

The existing local deployment is accessible through the ignored `baseline`
shortcut. The original machine deployment prompt also stays local. Public
configurations reference runtime assets through environment variables.

## Quick start: no GPU or dataset download required

Run from the repository root with Python 3.9 or newer:

```bash
PYTHONPATH=src python -m vln_robot list-components
PYTHONPATH=src python -m vln_robot validate --config configs/examples/grid_routes.json
PYTHONPATH=src python -m vln_robot run \
  --config configs/examples/grid_routes.json --output-dir .local/runs/grid_routes
PYTHONPATH=src python -m vln_robot run \
  --config configs/examples/grid_limit.json --output-dir .local/runs/grid_limit
PYTHONPATH=src python -m unittest discover -s tests -v
```

Grid is a synthetic 2D diagnostic environment with turning, forward movement,
collisions, and STOP. The Scripted policy follows predefined actions; it does
not demonstrate instruction understanding. All generic-runner results carry
`benchmark: false`. Use a new output directory for each run: the runner refuses
to overwrite existing evidence. You can also install into your own virtual
environment with `python -m pip install --no-deps -e .` and use `vln-robot`.

## Run Habitat and StreamVLN locally

On a new machine, copy and edit the local configuration to point to an external
runtime directory on a disk with sufficient capacity:

```bash
mkdir -p .local
test -e .local/paths.env || cp configs/paths.env.example .local/paths.env
# Edit .local/paths.env before activating the environment.
source scripts/activate.sh
```

If the local configuration already exists, use `source scripts/activate.sh`.
See the [pinned baseline integration guide](integrations/streamvln/README.md) for
dependencies, models, and scene preparation. Run public-scene diagnostics with:

```bash
CUDA_VISIBLE_DEVICES=1 python -m vln_robot run \
  --config configs/examples/habitat_public_scripted.json \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/modular_scripted_repeat"
CUDA_VISIBLE_DEVICES=1 python -m vln_robot run \
  --config configs/examples/habitat_public_streamvln.json \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/modular_streamvln_repeat"
```

Choose an available physical GPU. These examples address the selected device as
`cuda:0` / simulator GPU 0. Public-scene diagnostics have no R2R goal scoring.
On the deployment machine, all 11 required MP3D scenes are ready, and the real
R2R one-episode, 20-episode, 200-episode, and full **1,839-episode** evaluations
have completed. The full run achieved **SR 56.28%** and **SPL 0.5005**, with 100%
coverage and no technical errors (two RTX 4090 GPUs; the same model reaches SR
56.39% on the NVIDIA H200 used for the course report's comparisons). Independent
CPU scoring and trajectory checks passed; see the
[baseline report](doc/experiments/2026-09-16_r2r_baseline.md).

The [8 research demos](doc/demos/2026-09-16/README.md) come from the 20-episode
acceptance run and show success, stopping outside the success region, and a step
limit. These cases were selected deliberately; their success fraction does not
estimate full-benchmark performance. Use [scripts/run_legacy.sh](scripts/run_legacy.sh)
for the staged evaluation through the pinned baseline entry point.

The generic Habitat adapter also passed real GPU checks and a real R2R
single-episode model-loop diagnostic. These remain `benchmark: false`; full
protocol equivalence between the generic runner and formal R2R evaluation has
not been established. See the [additional interface validation](doc/experiments/2026-09-16_generic_runtime_hardening.md).

## Add an environment or dataset

See [contracts.py](src/vln_robot/contracts.py) and the [architecture](doc/architecture.md):

- Dataset: `load()` returns a list of `Episode` objects.
- Backend: `reset()`, `step()`, `metrics()`, and `close()`.
- Policy: `reset(Task, seed)`, `act(Observation)`, and `close()`.

Replace a component in the configuration with
`{"classpath": "team_package.simulator:TeamBackend", "options": {...}}` without
changing the runner. Policies receive instructions and sensor observations;
goal positions and reference trajectories remain on the evaluation side.
Custom plugins execute trusted local Python code and must be reviewed before
use. Policies may require different sensors and action scales; see the
architecture document.

## Publication checks and confidential material

```bash
bash scripts/install_hooks.sh
python scripts/check_publication.py
git add .
python scripts/check_publication.py --staged
python scripts/check_publication.py --history
git diff --cached --stat
```

Checks cover directory boundaries, large files, symlinks, common tokens,
private keys, personal filesystem paths, and nonpublic network addresses.
They report only filenames and rule names. The commit hook checks the entire
index; the push hook also checks reachable history. Install the hooks after
each new clone. Automated scanning cannot find every secret, so documents still
need human review.

Video exceptions require an exact reviewed path, byte count, and SHA-256.
New or replacement videos require review and a checker update; changing the
manifest alone cannot allow other binary files.

`doc/internal/` is neither synchronized by Git nor encrypted by ignore rules.
See the [public/internal collaboration boundary](doc/collaboration.md).
The team has not yet selected a project license; see [THIRD_PARTY.md](THIRD_PARTY.md)
for third-party code and patch scope.

### Repository-specific Git identity

Set the author with `git config --local user.name` and `user.email`. These
settings live only in this repository's `.git/config`, allowing a different
identity from other projects. Author metadata is separate from GitHub authentication.
The remote is `git@github.com:RealWayTrueX/VLM-Navigation.git`.

The deployment machine uses repository-local `core.sshCommand` to select a
dedicated SSH key and disable inherited keys and agent identities. The key
stays in an ignored local directory and is authorized as a repository-specific
GitHub deploy key with write access. New clones must configure their own
authentication. Inherited HTTPS credential helpers are also disabled locally,
and credentials are separated by repository path. Never put tokens in remote
URLs, scripts, or public documentation.
