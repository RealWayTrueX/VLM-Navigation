#!/bin/bash
# Fixed-baseline StreamVLN evaluation as one Slurm job on a GPU node (Madar H200 partition).
# Submit with scripts/submit_legacy_slurm.sh, which sets the account, resources and log path.
# Arguments go to scripts/run_legacy.sh; every allocated GPU is used unless --gpus is given.
#SBATCH --job-name=streamvln-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/activate.sh
# Make GL dispatch pick the node's NVIDIA EGL driver rather than a software fallback.
vendor=${VLN_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
[[ -f "$vendor" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor"
IFS=',' read -r -a allocated <<< "${CUDA_VISIBLE_DEVICES:?No GPU allocated}"
echo "host=$(hostname) job=$SLURM_JOB_ID cuda_visible_devices=$CUDA_VISIBLE_DEVICES cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version --format=csv,noheader
exec bash scripts/run_legacy.sh --foreground --launcher procs \
  --gpus "$(seq -s, 0 $(( ${#allocated[@]} - 1 )))" "$@"
