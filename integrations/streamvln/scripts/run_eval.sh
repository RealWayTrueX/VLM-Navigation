#!/usr/bin/env bash
# Strict launch, immutable run fingerprint, one/two GPU torchrun, durable process lock.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate_project.sh"
usage() {
  cat <<'EOF'
Usage: scripts/run_eval.sh --stage one|20|200|full --run-id NAME [--gpus 1|0,1]
       [--manifest FILE] [--config FILE] [--model DIR] [--sim-gpu-ids 0|0,1]
       [--seed 20260915] [--save-video] [--resume] [--foreground] [--preflight-only]
Default is persistent nohup/setsid. --gpus chooses CUDA_VISIBLE_DEVICES;
--sim-gpu-ids supplies Habitat EGL device IDs (default rank-local IDs).
Single-card CUDA_VISIBLE_DEVICES=1 maps Torch to cuda:0; EGL mapping must be measured.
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
    --save-video) save_video=1; shift;;
    --resume) resume=1; shift;;
    --foreground) foreground=1; shift;;
    --preflight-only) preflight_only=1; shift;;
    --help|-h) usage; exit 0;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2;;
  esac
done
[[ "$stage" =~ ^(one|20|200|full)$ ]] || { echo 'Invalid stage' >&2; exit 2; }
[[ "$gpus" =~ ^[01](,[01])?$ && "$gpus" != '0,0' && "$gpus" != '1,1' ]] || { echo 'Use --gpus 0, 1, 0,1, or 1,0' >&2; exit 2; }
[[ -n "$run_id" && "$run_id" =~ ^[A-Za-z0-9_.-]+$ && "$run_id" != '.' && "$run_id" != '..' ]] || { echo 'A safe --run-id is required' >&2; exit 2; }
if [[ -z "$manifest" ]]; then
  manifest_stage="$stage"
  [[ "$stage" == one ]] && manifest_stage=1
  manifest="$VLN_PROJECT_ROOT/configs/manifests/$manifest_stage.json"
fi
workers=1
[[ "$gpus" == *,* ]] && workers=2
if [[ -z "$sim_gpu_ids" ]]; then sim_gpu_ids=0; [[ $workers == 2 ]] && sim_gpu_ids=0,1; fi
IFS=',' read -r -a sim_ids <<< "$sim_gpu_ids"
[[ ${#sim_ids[@]} == "$workers" && "$sim_gpu_ids" =~ ^[0-9]+(,[0-9]+)?$ ]] || { echo '--sim-gpu-ids must give one integer per rank' >&2; exit 2; }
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
fi
python "$VLN_LEGACY_CODE_ROOT/scripts/eval_support.py" preflight \
  --project-root "$VLN_PROJECT_ROOT" --manifest "$manifest" --config "$config" --model "$model" \
  --report "$run_dir/preflight.json"
[[ $preflight_only == 1 ]] && exit 0
if [[ $foreground == 0 ]]; then
  VLN_RUN_LOCK_HELD="$run_dir" nohup setsid bash "$VLN_LEGACY_CODE_ROOT/scripts/run_eval.sh" \
    "${original_args[@]}" --foreground >"$run_dir/launcher.log" 2>&1 < /dev/null &
  child_pid=$!
  echo "$child_pid" > "$run_dir/launcher.pid"
  echo "Persistent supervisor PID=$child_pid; run=$run_dir; log=$run_dir/launcher.log"
  exit 0
fi
prepare_flags=()
[[ $resume == 1 ]] && prepare_flags+=(--resume)
[[ $save_video == 1 ]] && prepare_flags+=(--save-video)
python "$VLN_LEGACY_CODE_ROOT/scripts/eval_support.py" prepare-run \
  --project-root "$VLN_PROJECT_ROOT" --manifest "$manifest" --config "$config" --model "$model" \
  --run-dir "$run_dir" --gpus "$gpus" --sim-gpu-ids "$sim_gpu_ids" --seed "$seed" "${prepare_flags[@]}"
# Do not remove an earlier exitcode until the fingerprint/resume checks pass.
if [[ -f "$run_dir/exitcode" ]]; then mv "$run_dir/exitcode" "$run_dir/exitcode.previous.$(date +%s)"; fi
printf '%s\n' "$$" > "$run_dir/supervisor.pid"
ps -o pgid= -p "$$" | tr -d ' ' > "$run_dir/process_group"
finish() { local code=$?; printf '%s\n' "$code" > "$run_dir/exitcode.tmp"; mv "$run_dir/exitcode.tmp" "$run_dir/exitcode"; printf '%s\n' "$code" > "$run_dir/launcher_exitcode"; }
trap finish EXIT
cd "$VLN_PROJECT_ROOT/src/StreamVLN"
export CUDA_VISIBLE_DEVICES="$gpus"
export VLN_SIM_GPU_IDS="$sim_gpu_ids"
export PYTHONPATH="$VLN_LEGACY_CODE_ROOT/scripts:$PYTHONPATH"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
extra=()
[[ $save_video == 1 ]] && extra+=(--save_video)
set +e
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$workers" \
  --log-dir "$run_dir/torchrun" --redirects 3 --tee 3 \
  streamvln/streamvln_eval.py --model_path "$model" \
  --habitat_config_path "$run_dir/habitat_config.yaml" --eval_split val_unseen \
  --output_path "$run_dir" --manifest "$run_dir/manifest.json" --seed "$seed" \
  --num_frames 32 --num_history 8 --num_future_steps 4 --model_max_length 4096 "${extra[@]}"
eval_code=$?
python "$VLN_LEGACY_CODE_ROOT/scripts/summarize_results.py" --run-dir "$run_dir" --require-complete
summary_code=$?
set -e
[[ $eval_code == 0 ]] || exit "$eval_code"
exit "$summary_code"
