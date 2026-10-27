#!/bin/bash
# HPC-M0 acceptance in one GPU allocation: environment and EGL report, one episode with
# video, then the fixed 20-episode manifest under several launch layouts and with
# decision-logprob capture switched off. Every 20-episode run must reproduce the first
# one exactly (scripts/compare_runs.py); 20-episode scores are never interpreted.
# Usage: sbatch --account=PROJECT --output=LOG integrations/streamvln/slurm/acceptance.sbatch RUN_PREFIX
#SBATCH --job-name=streamvln-m0
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --time=02:00:00

set -uo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
prefix=${1:?Pass a run-id prefix}
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/activate.sh
vendor=${VLN_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
[[ -f "$vendor" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor"
outputs="$VLN_RUNTIME_ROOT/outputs"
echo "host=$(hostname) job=$SLURM_JOB_ID cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-} cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,compute_cap --format=csv,noheader
# Which processes hold compute (C) and graphics (G) contexts on which GPU, sampled during the runs.
(while sleep 30; do date -Is; nvidia-smi | sed -n '/Processes:/,$p'; done) > "$outputs/${prefix}_gpu_processes.log" 2>&1 &
sampler=$!
status=0
python integrations/streamvln/scripts/check_env.py --expected-gpus 1 \
  --output "$outputs/${prefix}_environment_check.json" > /dev/null || status=1
evaluate() { bash scripts/run_legacy.sh --foreground --launcher procs --gpus 0 "$@" || status=1; }
evaluate --stage one --run-id "${prefix}_one" --save-video
evaluate --stage 20 --run-id "${prefix}_20_p1"
evaluate --stage 20 --run-id "${prefix}_20_p2" --procs-per-gpu 2
evaluate --stage 20 --run-id "${prefix}_20_p3" --procs-per-gpu 3
export VLN_DECISION_LOGPROBS=0
evaluate --stage 20 --run-id "${prefix}_20_nolp"
unset VLN_DECISION_LOGPROBS
python scripts/compare_runs.py "$outputs/${prefix}_20_p1" "$outputs/${prefix}_20_p2" \
  "$outputs/${prefix}_20_p3" "$outputs/${prefix}_20_nolp" \
  --output "$outputs/${prefix}_layout_check.json" > /dev/null || status=1
kill "$sampler" 2>/dev/null
echo "acceptance status=$status"
exit "$status"
