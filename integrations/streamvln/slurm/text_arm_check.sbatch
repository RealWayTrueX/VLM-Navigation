#!/bin/bash
# Text-arm determinism check in one GPU allocation (ADR 0002): the fixed 20-episode manifest
# with the arm twice (actions must match exactly), and once with --prompt-arm none, which must
# reproduce a reference uniform 20-episode run (e.g. the HPC-M0 run on the previous patch).
# 20-episode scores are never interpreted.
# Usage: sbatch --account=PROJECT --output=LOG integrations/streamvln/slurm/text_arm_check.sbatch \
#          ARM RUN_PREFIX REFERENCE_RUN_DIR
#SBATCH --job-name=streamvln-text-arm-check
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --time=01:30:00

set -uo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
arm=${1:?Pass a prompt arm}
prefix=${2:?Pass a run-id prefix}
reference=${3:?Pass the reference uniform 20-episode run directory}
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/activate.sh
vendor=${VLN_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
[[ -f "$vendor" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor"
outputs="$VLN_RUNTIME_ROOT/outputs"
echo "host=$(hostname) job=$SLURM_JOB_ID cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-} cpus=$(nproc)"
status=0
evaluate() { bash scripts/run_legacy.sh --foreground --launcher procs --gpus 0 --procs-per-gpu 3 "$@" || status=1; }
evaluate --stage 20 --run-id "${prefix}_none"
evaluate --stage 20 --run-id "${prefix}_a" --prompt-arm "$arm"
evaluate --stage 20 --run-id "${prefix}_b" --prompt-arm "$arm"
python scripts/compare_runs.py "$outputs/${prefix}_a" "$outputs/${prefix}_b" \
  --output "$outputs/${prefix}_repeat_check.json" > /dev/null || status=1
python scripts/compare_runs.py "$reference" "$outputs/${prefix}_none" \
  --output "$outputs/${prefix}_regression_check.json" > /dev/null || status=1
echo "text arm check status=$status"
exit "$status"
