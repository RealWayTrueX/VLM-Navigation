# Pinned StreamVLN Baseline Integration

English | [简体中文](README.zh-CN.md)

This directory contains portable scripts for installation, data preparation, model checks, and evaluation, together with upstream patches.
See [upstream.lock.json](upstream.lock.json) for source versions and [configs](configs/) for dependencies.
The full upstream repository, data, weights, and run evidence are stored in an external runtime directory and are not distributed with this code repository.

## Using an Existing Deployment

Configure `.local/paths.env` at the repository root, then run:

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py --check-only
bash scripts/run_legacy.sh --stage one --run-id r2r_one --gpus 1 --preflight-only
```

The bridge entry point executes scripts from this repository while reusing the models, data, and controlled configurations in the runtime directory.
Moving the code changes the run fingerprint, so use a new run ID. Resume historical runs with their corresponding historical code.

## Building the Full Environment for a New Member

The core interfaces and Grid tests do not require the environment below. This pinned installation procedure is for the StreamVLN integration on Linux/CUDA 11.8.
Set up a runtime directory on an external disk with sufficient space, and set `VLN_CONDA_SH` in `.local/paths.env`
to the initialization script for an existing Conda installation before running these commands. Initial installation requires the Conda initialization script; it can be omitted when reusing an existing environment.

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py
bash integrations/streamvln/scripts/setup_env.sh
source scripts/activate.sh
python integrations/streamvln/scripts/prepare_data.py
python integrations/streamvln/scripts/prepare_weights.py
python scripts/prepare_public_scene.py
```

`bootstrap_legacy.py` fetches the pinned commit, applies evaluation patches, and preserves any existing differing configurations or conflicting source code.
The installation script runs in a subshell. Activate again after installation so that `python` in the parent shell uses the newly created project environment.
The installation script uses a separate prefix; model downloads are verified against official repository revisions and hashes.
`prepare_data.py` generates fixed R2R manifests and configurations with absolute paths within the runtime directory. **It does not download MP3D scenes.**
Prepare MP3D scenes after the team obtains official access materials. Keep the access script and source records only in
`private/mp3d_access/` under the external runtime directory; do not commit them to Git. Authorized members can run:

```bash
python scripts/prepare_mp3d.py \
  --official-script "$VLN_RUNTIME_ROOT/private/mp3d_access/download_mp.py" \
  --scans-index "$VLN_RUNTIME_ROOT/private/mp3d_access/scans.txt" --workers 2
```

The wrapper reads resource definitions from the official script and uses conditional HTTP Range requests to retrieve
the GLB files and original navmeshes needed by the fixed validation manifest, with support for resuming interrupted downloads.
It does not execute the official script's main function or regenerate navigation meshes.
Progress is saved to `docs/mp3d_download.json` in the runtime directory. Each file's ZIP CRC is checked, and a local SHA256 is recorded.
These local SHA256 hashes provide a basis for subsequent verification; they are not officially published hashes.

## Formal Baseline Sequence

```bash
bash scripts/run_legacy.sh --stage one --run-id r2r_one --gpus 1 --save-video
bash scripts/run_legacy.sh --stage 20 --run-id r2r_smoke20 --gpus 1 --save-video
```

Verify each stage before starting the next command. Preflight stops with a nonzero exit code if scenes are missing.
Use `--foreground` to run in the foreground of an existing persistent session. After the single-episode and 20-episode stages pass trajectory and video acceptance,
use the persistent supervisor to run 200 episodes followed by the full evaluation on two GPUs. The supervisor verifies exit codes and complete, valid records; a navigation success rate of zero is still a valid test result:

```bash
python scripts/run_benchmark_pipeline.py start --pipeline-id baseline_v1 \
  --stages 200 full --completed-stage one=r2r_one \
  --completed-stage 20=r2r_smoke20 --video-stages one,20
python scripts/run_benchmark_pipeline.py status --pipeline-id baseline_v1
python scripts/run_benchmark_pipeline.py stop --pipeline-id baseline_v1
python scripts/run_benchmark_pipeline.py resume --pipeline-id baseline_v1
```

Run `stop` only when you need to pause. Do not treat all four lines above as a sequential startup procedure.
After the 200-episode stage completes, the pipeline saves an estimate of resources for the full run and then continues evaluation.
Each stage uses a separate directory; supervisor state and historical attempts are saved in `outputs/pipelines/baseline_v1/`.
For standalone runs, use `--stage 200 --gpus 0,1` or `--stage full --gpus 0,1`.
To resume, retain the original configuration, code, and device assignments and add `--resume`. Summarization requires complete coverage:

```bash
python integrations/streamvln/scripts/summarize_results.py \
  --run-dir "$VLN_RUNTIME_ROOT/outputs/baseline_v1_full" --require-complete
python -m unittest discover -s integrations/streamvln/tests -p 'test_*.py' -v
```

## Memory-Probe Diagnostic (G1)

`run_eval.sh --memory-mode uniform|none|recent|oracle|foreign|current|shuffle|reverse|black [--memory-seed N]` changes only what fills the 8 memory slots
at each 32-step session start; `uniform` (the default) is the upstream rule. The mode is part of the run
fingerprint, and summaries mark every other mode as a diagnostic intervention. Patch v2 adds this option;
an existing runtime checkout with the v1 patch is upgraded with `python scripts/bootstrap_legacy.py --upgrade-patch`,
which reverses only the recorded v1 patch and never resets other edits. Verify the patched evaluator without a GPU or
simulator using `python integrations/streamvln/tests/memory_probe_harness.py --upstream "$VLN_STREAMVLN_ROOT"`.
Protocol, commands, and decision rules: [G1 experiment record](../../doc/experiments/2026-10-10_g1_memory_probe.md).

## Running on HPC (Slurm)

When the cluster login node has micromamba but no CUDA toolkit (for example Madar), set
`VLN_MAMBA_EXE` (the micromamba executable) and `VLN_FLASH_ATTN_WHEEL` (the official prebuilt
`flash_attn-2.6.3+cu118torch2.1cxx11abiFALSE-cp39` wheel, the same file that
`pip install flash-attn==2.6.3` downloads on a machine with CUDA) in `.local/paths.env`;
the rest of `setup_env.sh` is unchanged. The Slurm account goes into `VLN_SLURM_ACCOUNT` in the same file.

If the cluster's system libstdc++ is older than the environment's (Madar's EL9 nodes ship GCC 11),
Torch loads the system copy first, and Habitat's `quaternion` → `numba` → `libLLVM-14` import then fails
because `GLIBCXX_3.4.30` is not found. Preload the environment's copy from `.local/paths.env`:

```bash
case ":${LD_PRELOAD:-}:" in
  *":$VLN_ENV_PREFIX/lib/libstdc++.so.6:"*) ;;
  *) export LD_PRELOAD="$VLN_ENV_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" ;;
esac
```

Jobs launch with `--launcher procs`: one independent process per rank and no process group, so several
ranks can share a GPU (`--procs-per-gpu`). Per-episode seeds depend only on the episode key, so the rank
split should not change results; every new layout is still checked first with `scripts/compare_runs.py`,
which requires identical actions episode by episode on the 20-episode manifest.

```bash
# One allocation: environment and EGL check, one episode with video, 20-episode layout and logprob-off checks
sbatch --account="$VLN_SLURM_ACCOUNT" --output="$VLN_RUNTIME_ROOT/logs/slurm/%x-%j.out" \
  integrations/streamvln/slurm/acceptance.sbatch hpc_m0
# Formal run; after a timeout or interruption resubmit the same arguments plus --resume
bash scripts/submit_legacy_slurm.sh --gpus-per-job 1 --time 12:00:00 -- \
  --stage full --run-id NAME --procs-per-gpu 3 [--memory-mode MODE] [--resume]
```

Hopper GPUs (H100/H200) rasterize on very few units, and on Madar a GPU-rendered step took about 5 s.
`--renderer llvmpipe` renders with Mesa's software rasterizer on the job's CPUs instead (the policy stays on
the GPU; Basis textures stay in BC7 as on NVIDIA drivers; frames do not depend on the thread count). Its
images differ from GPU rendering, so the renderer enters the fingerprint, and llvmpipe runs pair only with
llvmpipe runs. `integrations/streamvln/slurm/diagnose.sbatch` measures both renderers on a new machine.

The run fingerprint records GPU model and compute capability, and `analyze_memory_probe.py` refuses to pair
runs from different hardware by default. Patch v4 also records decision log-probabilities
(`decision_logprobs`) in every generation trace: it only reads logits and leaves decoding unchanged;
`VLN_DECISION_LOGPROBS=0` turns it off. Patch v8 can also keep, for probing, the hidden state of the
forward call that generated each call's first action token: `VLN_HIDDEN_STATE_LAYERS=12,18,24,28` names
decoder layers (1 = first); forward hooks write one `hidden_rank_<r>/<episode>.npz` per episode with the
decision steps and one float16 vector per layer. Decoding is unchanged, and the variable is not in the
fingerprint. Patch v9 adds the stop gate's mode `probe` (a linear probe on that hidden state judges each
proposed stop; the probe file comes from `VLN_PROBE_GATE` and its hash enters the fingerprint). Patch v10
adds `--recovery escape` (`collision_recovery.py`): once `--recovery-blocked` forward moves in a row have
left the agent in place, the next action chunk that again moves forward is replaced by two turns and two
forward moves, on the side the navigator prefers; the setting enters the fingerprint and combines with the
stop gate. Patch v11 adds `--warmup spin` (`warmup.py`): the agent turns once around in place before the
navigator's first decision (32 turns ending at the start heading), so that the memory of its first session
shows the start room from six headings. Patch v12 adds `--ensemble mirror` (`mirror_ensemble.py`): every
decision call is asked again with its images flipped left to right and left and right swapped in the
instruction, and the reply whose first action is more probable over the two calls is executed; each world keeps
its own conversation, and both continue from the executed reply. Patch v13 fixes how v12 cuts a reply from the
cache of a session's first call, which holds empty layers (StreamVLN's `config.json` names 32 decoder layers in
a leftover `text_config`, its model has 28); v12 stopped there with a `TypeError`. Patch v14 keeps the usual
world's prompts those of the evaluation without the ensemble: upstream names each call's image with a phrase
drawn from the random stream seeded per episode, and in v12 and v13 the mirrored call took a draw of its own, so
from the second call on the usual world got other phrases. The mirrored call now takes the usual call's phrase
and leaves the stream as it was. Patch v15 adds the memory mode `oracle_distinct` (CVPR memory study): as `oracle`, but
no slot may hold a uniform frame, so the picked frames always differ from the standard ones; the other modes are unchanged. Patch v16 takes
the annotation file that the evaluator requires at start from the manifest's dataset (`eval_support.annotation_path`) instead
of the R2R path written into v15, so that RxR-CE manifests run (RxR record); for R2R manifests the required file is the
same as before, and nothing else changes.

## Text Arms (ADR 0002)

`run_eval.sh --prompt-arm NAME` adds fixed text at scheduled decision calls of each episode and leaves every
other call identical to upstream (patch v5). The exact text and call numbers are defined in
[`scripts/prompt_arms.py`](scripts/prompt_arms.py); the file's hash and the arm name enter the run fingerprint,
and the default `none` is the upstream prompt. Text arms are reported in their own table, not in the
`--memory-mode` ladder; `scripts/analyze_text_arm.py --baseline-run <uniform, same hardware> --arm-run <arm>`
pairs them and uses the actions before the baseline's decision call 2 as the determinism prefix.

## Scene, Trajectory, and Demonstration Audits

Scene acceptance reads the original episode starting poses without snapping them to the navmesh, and checks sensors, navigation meshes, and actual GPU mappings:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/check_mp3d_scene.py --help
python scripts/audit_r2r_trace.py --help
python scripts/analyze_benchmark.py \
  --run-dir "$VLN_RUNTIME_ROOT/outputs/baseline_v1_full" \
  --demo-run-dir "$VLN_RUNTIME_ROOT/outputs/r2r_smoke20" --demo-count 8 \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/baseline_v1_analysis"
```

The analysis tool summarizes observable failure patterns from completed records and selects existing videos by outcome type and scene diversity.
Videos correspond directly to the original records; trajectories are not regenerated. `audit_r2r_trace.py` independently recomputes
SR/SPL/Oracle Success using the original navmesh and can run FFprobe checks and full FFmpeg decoding on videos.
Raw instructions, logs, trajectories, and videos remain in the external runtime area; the team writes sanitized summaries in `doc/experiments/`.

All current generic-runner experiments are labeled diagnostic. Formal R2R scores still come from this pinned entry point; per-episode equivalence of the new adapters on real R2R has not yet been established.
Public-scene closed loops, core unit tests, and multi-GPU tests using synthetic records cannot serve as SR/SPL reproduction results.

The wrapper's `--model_max_length 4096` is the official tokenizer parameter, not a verified hard limit on the entire context.
The checkpoint uses a slice value of 32768 during a single multimodal concatenation stage; the cache across calls is still managed by upstream logic.
See the [baseline measurement record](../../doc/experiments/2026-09-16_r2r_baseline.md) for the actual input usage and comparability limitations.
