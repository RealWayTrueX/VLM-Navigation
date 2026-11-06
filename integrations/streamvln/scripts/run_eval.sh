#!/usr/bin/env bash
# Strict launch, immutable run fingerprint, multi-GPU torchrun or per-rank processes, durable process lock.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate_project.sh"
usage() {
  cat <<'EOF'
Usage: scripts/run_eval.sh --stage one|20|200|full --run-id NAME [--gpus 1|0,1|0,1,2,3]
       [--manifest FILE] [--config FILE] [--model DIR] [--sim-gpu-ids 0|0,1]
       [--seed 20260915] [--memory-mode MODE] [--memory-seed 0]
       [--launcher torchrun|procs] [--procs-per-gpu 1] [--prompt-arm none]
       [--renderer gpu|llvmpipe] [--save-video] [--resume] [--foreground] [--preflight-only]
       [--stop-gate none|recent|jepa|probe --verifier-socket PATH --verifier-identity FILE
        [--gate-variant checklist] [--gate-suppress-steps 8] [--gate-max-rejections 2]
        [--gate-tau 0.95] [--gate-unresolved reject|accept]] [--recovery none|escape [--recovery-blocked 4]]
       [--warmup none|spin] [--ensemble none|mirror]
Default is persistent nohup/setsid. --gpus chooses CUDA_VISIBLE_DEVICES;
--memory-mode other than uniform is a G1 diagnostic intervention (memory_probe.py)
and never replaces the baseline; uniform reproduces the upstream memory rule.
MODE: uniform|none|recent|oracle|oracle_distinct|foreign|current|shuffle|reverse|black.
--prompt-arm other than none (prompt_arms.py) adds fixed text at scheduled decision
calls; it is a text arm (ADR 0002), reported separately from the memory modes.
--sim-gpu-ids supplies Habitat EGL device IDs (default rank-local IDs).
Single-card CUDA_VISIBLE_DEVICES=1 maps Torch to cuda:0, and EGL numbers that card 0 as well.
--launcher procs (Slurm) starts one process per rank without a process group, so
--procs-per-gpu ranks can share a GPU. Rank r uses entry r mod N of --gpus, where
entries index the devices already visible to this script (e.g. Slurm's allocation).
Each rank's process sees only that GPU, as device 0, so its EGL device is 0 (any other
ID fails at the rank's first episode with 'unable to find CUDA device').
--renderer llvmpipe renders with Mesa's software rasterizer on this job's CPUs instead of
the NVIDIA EGL driver (Hopper GPUs rasterize on very few units); the policy stays on the GPU.
Its images differ from GPU rendering, so it is recorded in the fingerprint as its own condition.
--stop-gate other than none (stop_gate.py, SV record) asks the running stop-verifier service
(verifier_server.py) about every proposed STOP; its settings and the service's identity enter
the fingerprint. The split (val_unseen, or val_seen for verifier development) comes from the manifest.
--lookback retreat|early|judge (lookback.py, SV2 record) changes where the agent stops: it returns
--lookback-distance metres along its own path, stops once STOP's first-action probability exceeds
--lookback-threshold, or returns to the keyframe within --lookback-window metres that the service's
judge picks. It is never combined with --stop-gate; 'judge' needs the service like the gate.
--recovery escape (collision_recovery.py, SV2 record) replaces the navigator's action chunk by two
turns and two forward moves once --recovery-blocked forward moves in a row left the agent in place;
it combines with the stop gate and enters the fingerprint.
--warmup spin (warmup.py, SV2 record) turns the agent once around in place before the navigator's first
decision (32 turns ending at the start heading), so that its first session's memory shows the start room.
--ensemble mirror (mirror_ensemble.py, SV2 record) asks every decision call again with the images flipped
left to right and left and right swapped in the instruction, and executes the reply whose first action is
more probable over the two calls; both conversations continue from the executed reply.
EOF
}
stage=one
run_id=""
gpus=1
sim_gpu_ids=""
manifest=""
config="$VLN_PROJECT_ROOT/configs/vln_r2r.yaml"
model="$VLN_MODEL_DIR"
seed=20260915
memory_mode=uniform
memory_seed=0
launcher=torchrun
procs_per_gpu=1
prompt_arm=none
renderer=gpu
stop_gate=none
gate_variant=checklist
gate_suppress_steps=8
gate_max_rejections=2
gate_tau=0.95
gate_unresolved=reject
lookback=none
lookback_distance=1.0
lookback_threshold=0.2
lookback_window=2.0
recovery=none
recovery_blocked=4
warmup=none
ensemble=none
verifier_socket=""
verifier_identity=""
save_video=0
resume=0
foreground=0
preflight_only=0
original_args=("$@")
while (($#)); do
  case "$1" in
    --stage) stage=$2; shift 2;;
    --run-id) run_id=$2; shift 2;;
    --gpus) gpus=$2; shift 2;;
    --sim-gpu-ids) sim_gpu_ids=$2; shift 2;;
    --manifest) manifest=$2; shift 2;;
    --config) config=$2; shift 2;;
    --model) model=$2; shift 2;;
    --seed) seed=$2; shift 2;;
    --memory-mode) memory_mode=$2; shift 2;;
    --memory-seed) memory_seed=$2; shift 2;;
    --launcher) launcher=$2; shift 2;;
    --procs-per-gpu) procs_per_gpu=$2; shift 2;;
    --prompt-arm) prompt_arm=$2; shift 2;;
    --renderer) renderer=$2; shift 2;;
    --stop-gate) stop_gate=$2; shift 2;;
    --gate-variant) gate_variant=$2; shift 2;;
    --gate-suppress-steps) gate_suppress_steps=$2; shift 2;;
    --gate-max-rejections) gate_max_rejections=$2; shift 2;;
    --gate-tau) gate_tau=$2; shift 2;;
    --gate-unresolved) gate_unresolved=$2; shift 2;;
    --lookback) lookback=$2; shift 2;;
    --lookback-distance) lookback_distance=$2; shift 2;;
    --lookback-threshold) lookback_threshold=$2; shift 2;;
    --lookback-window) lookback_window=$2; shift 2;;
    --recovery) recovery=$2; shift 2;;
    --recovery-blocked) recovery_blocked=$2; shift 2;;
    --warmup) warmup=$2; shift 2;;
    --ensemble) ensemble=$2; shift 2;;
    --verifier-socket) verifier_socket=$2; shift 2;;
    --verifier-identity) verifier_identity=$2; shift 2;;
    --save-video) save_video=1; shift;;
    --resume) resume=1; shift;;
    --foreground) foreground=1; shift;;
    --preflight-only) preflight_only=1; shift;;
    --help|-h) usage; exit 0;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2;;
  esac
done
[[ "$stage" =~ ^(one|20|200|full)$ ]] || { echo 'Invalid stage' >&2; exit 2; }
[[ "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Use --gpus as comma-separated device indices, e.g. 0 or 0,1' >&2; exit 2; }
IFS=',' read -r -a gpu_list <<< "$gpus"
[[ $(printf '%s\n' "${gpu_list[@]}" | sort -u | wc -l) == "${#gpu_list[@]}" ]] || { echo '--gpus entries must be distinct' >&2; exit 2; }
[[ "$launcher" =~ ^(torchrun|procs)$ ]] || { echo '--launcher must be torchrun or procs' >&2; exit 2; }
[[ "$procs_per_gpu" =~ ^[1-9][0-9]*$ ]] || { echo '--procs-per-gpu must be a positive integer' >&2; exit 2; }
[[ $launcher == procs || $procs_per_gpu == 1 ]] || { echo 'Several processes per GPU need --launcher procs' >&2; exit 2; }
[[ -n "$run_id" && "$run_id" =~ ^[A-Za-z0-9_.-]+$ && "$run_id" != '.' && "$run_id" != '..' ]] || { echo 'A safe --run-id is required' >&2; exit 2; }
[[ "$memory_mode" =~ ^(uniform|none|recent|oracle|oracle_distinct|foreign|current|shuffle|reverse|black)$ ]] || { echo 'Invalid --memory-mode' >&2; exit 2; }
[[ "$memory_seed" =~ ^[0-9]+$ ]] || { echo '--memory-seed must be a non-negative integer' >&2; exit 2; }
[[ "$prompt_arm" =~ ^[A-Za-z0-9_]+$ ]] || { echo 'Invalid --prompt-arm' >&2; exit 2; }
[[ "$renderer" =~ ^(gpu|llvmpipe)$ ]] || { echo '--renderer must be gpu or llvmpipe' >&2; exit 2; }
[[ "$stop_gate" =~ ^(none|recent|jepa|probe)$ ]] || { echo '--stop-gate must be none, recent, jepa or probe' >&2; exit 2; }
[[ $stop_gate != probe || -f "${VLN_PROBE_GATE:-}" ]] || { echo '--stop-gate probe needs the probe file in VLN_PROBE_GATE' >&2; exit 2; }
[[ "$gate_variant" =~ ^(checklist|arrival_only|current_only)$ ]] || { echo 'Invalid --gate-variant' >&2; exit 2; }
[[ "$gate_suppress_steps" =~ ^[0-9]+$ && "$gate_max_rejections" =~ ^[0-9]+$ ]] || { echo '--gate-suppress-steps and --gate-max-rejections must be non-negative integers' >&2; exit 2; }
[[ "$gate_tau" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || { echo '--gate-tau must be a number in [0, 1]' >&2; exit 2; }
[[ "$gate_unresolved" =~ ^(reject|accept)$ ]] || { echo '--gate-unresolved must be reject or accept' >&2; exit 2; }
[[ "$lookback" =~ ^(none|retreat|early|judge)$ ]] || { echo '--lookback must be none, retreat, early or judge' >&2; exit 2; }
for value in "$lookback_distance" "$lookback_threshold" "$lookback_window"; do
  [[ "$value" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo '--lookback-distance, -threshold and -window must be non-negative numbers' >&2; exit 2; }
done
[[ $stop_gate == none || $lookback == none ]] || { echo '--stop-gate and --lookback are separate experiments' >&2; exit 2; }
[[ "$recovery" =~ ^(none|escape)$ ]] || { echo '--recovery must be none or escape' >&2; exit 2; }
[[ "$recovery_blocked" =~ ^[1-9][0-9]*$ ]] || { echo '--recovery-blocked must be a positive integer' >&2; exit 2; }
[[ "$warmup" =~ ^(none|spin)$ ]] || { echo '--warmup must be none or spin' >&2; exit 2; }
[[ "$ensemble" =~ ^(none|mirror)$ ]] || { echo '--ensemble must be none or mirror' >&2; exit 2; }
if [[ $stop_gate != none || $lookback == judge ]]; then
  [[ -S "$verifier_socket" ]] || { echo "--stop-gate $stop_gate / --lookback $lookback needs a running verifier service (--verifier-socket)" >&2; exit 2; }
  [[ -f "$verifier_identity" ]] || { echo "--stop-gate $stop_gate / --lookback $lookback needs the service's --verifier-identity file" >&2; exit 2; }
fi
if [[ $renderer == llvmpipe ]]; then
  mesa_vendor=${VLN_MESA_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}
  [[ -f "$mesa_vendor" ]] || { echo "--renderer llvmpipe needs Mesa's EGL vendor file: $mesa_vendor" >&2; exit 2; }
fi
if [[ -z "$manifest" ]]; then
  manifest_stage="$stage"
  [[ "$stage" == one ]] && manifest_stage=1
  manifest="$VLN_PROJECT_ROOT/configs/manifests/$manifest_stage.json"
fi
split=$(python "$VLN_LEGACY_CODE_ROOT/scripts/eval_support.py" manifest-split --manifest "$manifest")
workers=$(( ${#gpu_list[@]} * procs_per_gpu ))
if [[ -z "$sim_gpu_ids" ]]; then
  # torchrun: rank-local CUDA ordinals 0..N-1; procs: 0, the only device a rank's process sees.
  # llvmpipe: -1, so EGL takes its first (Mesa software) device instead of a CUDA device.
  if [[ $renderer == llvmpipe ]]; then sim_gpu_ids=$(printf -- '-1,%.0s' "${gpu_list[@]}"); sim_gpu_ids=${sim_gpu_ids%,}
  elif [[ $launcher == torchrun ]]; then sim_gpu_ids=$(seq -s, 0 $(( ${#gpu_list[@]} - 1 )))
  else sim_gpu_ids=$(printf -- '0,%.0s' "${gpu_list[@]}"); sim_gpu_ids=${sim_gpu_ids%,}; fi
fi
IFS=',' read -r -a sim_ids <<< "$sim_gpu_ids"
sim_pattern='^[0-9]+(,[0-9]+)*$'
[[ $renderer == gpu ]] || sim_pattern='^-1(,-1)*$'
[[ ${#sim_ids[@]} == "${#gpu_list[@]}" && "$sim_gpu_ids" =~ $sim_pattern ]] || { echo '--sim-gpu-ids must give one integer per --gpus entry (-1 with --renderer llvmpipe)' >&2; exit 2; }
[[ $launcher != procs || $renderer != gpu || "$sim_gpu_ids" =~ ^0(,0)*$ ]] || { echo '--launcher procs: each rank sees only its own GPU, as device 0, so --sim-gpu-ids must be 0 for every --gpus entry' >&2; exit 2; }
# Devices already visible to this script (e.g. Slurm's allocation); procs entries index this list.
IFS=',' read -r -a visible <<< "${CUDA_VISIBLE_DEVICES:-}"
if [[ $launcher == procs && ${#visible[@]} -gt 0 ]]; then
  for entry in "${gpu_list[@]}"; do
    (( entry < ${#visible[@]} )) || { echo "--gpus entry $entry is outside CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2; exit 2; }
  done
fi
run_dir="$VLN_PROJECT_ROOT/outputs/$run_id"
mkdir -p "$run_dir"
# This file descriptor is inherited by the detached supervisor and torchrun.
if [[ ${VLN_RUN_LOCK_HELD:-} != "$run_dir" ]]; then
  exec 9>"$run_dir/.run.lock"
  flock -n 9 || { echo "Run is already active: $run_dir" >&2; exit 2; }
fi
if [[ $foreground == 1 ]]; then
  # Also retain failures that occur before torchrun starts (e.g. resume rejection).
  launch_finish() { local code=$?; printf '%s\n' "$code" > "$run_dir/launcher_exitcode"; }
  trap launch_finish EXIT
  if [[ -n ${VLN_LAUNCH_READY_FILE:-} ]]; then
    # The parent must stay alive until setsid and activation have completed.
    # A PID returned by '&' alone does not prove that the child detached.
    read -r ready_pgid ready_sid < <(ps -o pgid= -o sid= -p "$$")
    [[ "$ready_pgid" == "$$" && "$ready_sid" == "$$" ]] || {
      echo 'Background supervisor did not enter its own session' >&2; exit 2;
    }
    printf '%s %s %s\n' "$$" "$ready_pgid" "$ready_sid" > "$VLN_LAUNCH_READY_FILE.tmp"
    mv "$VLN_LAUNCH_READY_FILE.tmp" "$VLN_LAUNCH_READY_FILE"
    unset VLN_LAUNCH_READY_FILE
  fi
fi
python "$VLN_LEGACY_CODE_ROOT/scripts/eval_support.py" preflight \
  --project-root "$VLN_PROJECT_ROOT" --manifest "$manifest" --config "$config" --model "$model" \
  --report "$run_dir/preflight.json"
[[ $preflight_only == 1 ]] && exit 0
if [[ $foreground == 0 ]]; then
  ready_file=$(mktemp "$run_dir/.launcher_ready.XXXXXXXX")
  if [[ -f "$run_dir/launcher_exitcode" ]]; then
    mv "$run_dir/launcher_exitcode" "$run_dir/launcher_exitcode.previous.$(date +%s%N)"
  fi
  VLN_RUN_LOCK_HELD="$run_dir" VLN_LAUNCH_READY_FILE="$ready_file" \
    nohup setsid bash "$VLN_LEGACY_CODE_ROOT/scripts/run_eval.sh" \
    "${original_args[@]}" --foreground >"$run_dir/launcher.log" 2>&1 < /dev/null &
  child_pid=$!
  ready=0
  for ((attempt=0; attempt<300; attempt++)); do
    if [[ -s "$ready_file" ]]; then ready=1; break; fi
    if ! kill -0 "$child_pid" 2>/dev/null; then break; fi
    sleep 0.1
  done
  if [[ $ready != 1 ]]; then
    launch_code=124
    if kill -0 "$child_pid" 2>/dev/null; then
      kill -TERM "$child_pid" 2>/dev/null || true
    else
      launch_code=0
      wait "$child_pid" || launch_code=$?
      [[ $launch_code != 0 ]] || launch_code=2
    fi
    printf '%s\n' "$launch_code" > "$run_dir/launcher_exitcode"
    rm -f "$ready_file" "$ready_file.tmp"
    echo "Background startup failed (exit=$launch_code); inspect $run_dir/launcher.log" >&2
    exit "$launch_code"
  fi
  read -r supervisor_pid supervisor_pgid supervisor_sid < "$ready_file"
  rm -f "$ready_file"
  printf '%s\n' "$supervisor_pid" > "$run_dir/launcher.pid"
  printf '{"pid":%s,"pgid":%s,"sid":%s,"handshake":"detached_supervisor_ready"}\n' \
    "$supervisor_pid" "$supervisor_pgid" "$supervisor_sid" > "$run_dir/launcher_ready.json"
  if ! kill -0 "$supervisor_pid" 2>/dev/null; then
    launch_code=$(cat "$run_dir/launcher_exitcode" 2>/dev/null || echo 2)
    [[ "$launch_code" == 0 ]] || {
      echo "Background supervisor exited during startup; inspect $run_dir/launcher.log" >&2
      exit "$launch_code"
    }
    echo "Supervisor already exited successfully; inspect run artifacts: $run_dir"
    exit 0
  fi
  echo "Detached supervisor ready PID=$supervisor_pid; run=$run_dir; log=$run_dir/launcher.log"
  echo 'Startup acknowledgement is not evaluation completion; inspect exitcode and summary.json.'
  exit 0
fi
prepare_flags=()
[[ $resume == 1 ]] && prepare_flags+=(--resume)
[[ $save_video == 1 ]] && prepare_flags+=(--save-video)
[[ $stop_gate != none || $lookback == judge ]] && prepare_flags+=(--verifier-identity "$verifier_identity")
python "$VLN_LEGACY_CODE_ROOT/scripts/eval_support.py" prepare-run \
  --project-root "$VLN_PROJECT_ROOT" --manifest "$manifest" --config "$config" --model "$model" \
  --run-dir "$run_dir" --gpus "$gpus" --sim-gpu-ids "$sim_gpu_ids" --seed "$seed" \
  --memory-mode "$memory_mode" --memory-seed "$memory_seed" \
  --launcher "$launcher" --procs-per-gpu "$procs_per_gpu" --prompt-arm "$prompt_arm" \
  --renderer "$renderer" --stop-gate "$stop_gate" --gate-variant "$gate_variant" \
  --gate-suppress-steps "$gate_suppress_steps" --gate-max-rejections "$gate_max_rejections" \
  --gate-tau "$gate_tau" --gate-unresolved "$gate_unresolved" --lookback "$lookback" \
  --lookback-distance "$lookback_distance" --lookback-threshold "$lookback_threshold" \
  --lookback-window "$lookback_window" --recovery "$recovery" --recovery-blocked "$recovery_blocked" \
  --warmup "$warmup" --ensemble "$ensemble" "${prepare_flags[@]}"
# Do not remove an earlier exitcode until the fingerprint/resume checks pass.
if [[ -f "$run_dir/exitcode" ]]; then mv "$run_dir/exitcode" "$run_dir/exitcode.previous.$(date +%s)"; fi
printf '%s\n' "$$" > "$run_dir/supervisor.pid"
ps -o pgid= -p "$$" | tr -d ' ' > "$run_dir/process_group"
finish() { local code=$?; printf '%s\n' "$code" > "$run_dir/exitcode.tmp"; mv "$run_dir/exitcode.tmp" "$run_dir/exitcode"; printf '%s\n' "$code" > "$run_dir/launcher_exitcode"; }
trap finish EXIT
cd "$VLN_PROJECT_ROOT/src/StreamVLN"
export PYTHONPATH="$VLN_LEGACY_CODE_ROOT/scripts:$PYTHONPATH"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
extra=()
[[ $save_video == 1 ]] && extra+=(--save_video)
[[ $stop_gate != none || $lookback == judge ]] && extra+=(--verifier_socket "$verifier_socket")
eval_args=(streamvln/streamvln_eval.py --model_path "$model"
  --habitat_config_path "$run_dir/habitat_config.yaml" --eval_split "$split"
  --output_path "$run_dir" --manifest "$run_dir/manifest.json" --seed "$seed"
  --num_frames 32 --num_history 8 --num_future_steps 4 --model_max_length 4096
  --memory_mode "$memory_mode" --memory_seed "$memory_seed" --prompt_arm "$prompt_arm"
  --stop_gate "$stop_gate" --gate_variant "$gate_variant" --gate_suppress_steps "$gate_suppress_steps"
  --gate_max_rejections "$gate_max_rejections" --gate_tau "$gate_tau" --gate_unresolved "$gate_unresolved"
  --lookback "$lookback" --lookback_distance "$lookback_distance" --lookback_threshold "$lookback_threshold"
  --lookback_window "$lookback_window" --recovery "$recovery" --recovery_blocked "$recovery_blocked"
  --warmup "$warmup" --ensemble "$ensemble" "${extra[@]}")
threads=$(( $(nproc) / workers ))
(( threads > 0 )) || threads=1
if [[ $renderer == llvmpipe ]]; then
  # Hiding ASTC keeps habitat-sim's Basis textures in BC7, the format it uses on NVIDIA GPUs.
  export __EGL_VENDOR_LIBRARY_FILENAMES="$mesa_vendor"
  export MESA_EXTENSION_OVERRIDE=-GL_KHR_texture_compression_astc_ldr
  export LP_NUM_THREADS="$threads"
fi
set +e
if [[ $launcher == procs ]]; then
  # One process per rank and no process group; rank r runs on --gpus entry r mod N.
  mkdir -p "$run_dir/ranks"
  pids=()
  for ((rank = 0; rank < workers; rank++)); do
    slot=$(( rank % ${#gpu_list[@]} ))
    device=${gpu_list[$slot]}
    (( ${#visible[@]} == 0 )) || device=${visible[$device]}
    env -u RANK -u WORLD_SIZE -u LOCAL_RANK VLN_RANK="$rank" VLN_WORLD_SIZE="$workers" \
      CUDA_VISIBLE_DEVICES="$device" VLN_SIM_GPU_IDS="${sim_ids[$slot]}" \
      OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" \
      python "${eval_args[@]}" > "$run_dir/ranks/rank_$rank.log" 2>&1 &
    pids+=($!)
  done
  eval_code=0
  for pid in "${pids[@]}"; do wait "$pid" || eval_code=$?; done
else
  export CUDA_VISIBLE_DEVICES="$gpus"
  export VLN_SIM_GPU_IDS="$sim_gpu_ids"
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$workers" \
    --log-dir "$run_dir/torchrun" --redirects 3 --tee 3 "${eval_args[@]}"
  eval_code=$?
fi
python "$VLN_LEGACY_CODE_ROOT/scripts/summarize_results.py" --run-dir "$run_dir" --require-complete
summary_code=$?
set -e
[[ $eval_code == 0 ]] || exit "$eval_code"
exit "$summary_code"
