#!/bin/bash
# Submit from the project repository root with sbatch --account=PROJECT_CODE ...
# Load site modules before submission, or add site module commands below.
#SBATCH --job-name=langmap-project
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=langmap-project-%j.out

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
: "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${VLN_CORE_PYTHON:?Absolute path to the core Python 3.9+ interpreter}"
: "${VLN_LANGMAP_RUNTIME_ROOT:?External runtime directory}"
: "${VLN_LANGMAP_GL_PRELOAD:?Explicit system graphics library paths}"
: "${VLN_LANGMAP_EGL_VENDOR_JSON:?NVIDIA EGL vendor JSON path}"
cd -- "$SLURM_SUBMIT_DIR"
configuration="${1:-configs/examples/langmap_public_scripted.json}"
test -f "$configuration"
export VLN_LANGMAP_RUN_ID="public_scripted_${SLURM_JOB_ID}"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
ulimit -c 0
"$VLN_CORE_PYTHON" -m vln_robot validate --config "$configuration"
"$VLN_CORE_PYTHON" -m vln_robot run --config "$configuration" \
    --output-dir "$VLN_LANGMAP_RUNTIME_ROOT/outputs/$VLN_LANGMAP_RUN_ID"
