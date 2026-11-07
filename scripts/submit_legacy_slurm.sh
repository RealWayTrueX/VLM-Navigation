#!/usr/bin/env bash
# Submit a fixed-baseline StreamVLN evaluation to Slurm (integrations/streamvln/slurm/eval.sbatch).
# Usage: scripts/submit_legacy_slurm.sh [--gpus-per-job 1] [--cpus-per-gpu 8] [--mem-per-gpu 128]
#          [--time 12:00:00] [--dependency SPEC] [--exclude NODES] -- <scripts/run_legacy.sh arguments>
# The account (VLN_SLURM_ACCOUNT), the runtime root and the default node exclusion (VLN_SLURM_EXCLUDE)
# come from .local/paths.env, as for scripts/submit_dl.sh.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate.sh"
: "${VLN_SLURM_ACCOUNT:?Set VLN_SLURM_ACCOUNT in .local/paths.env}"
gpus=1
cpus=8
mem=128
time=12:00:00
exclude=${VLN_SLURM_EXCLUDE:-}
extra=()
while (($#)); do
  case "$1" in
    --gpus-per-job) gpus=$2; shift 2;;
    --cpus-per-gpu) cpus=$2; shift 2;;
    --mem-per-gpu) mem=$2; shift 2;;
    --time) time=$2; shift 2;;
    --dependency) extra+=(--dependency="$2"); shift 2;;
    --exclude) exclude=$2; shift 2;;
    --) shift; break;;
    *) echo "Unknown option $1; run_legacy.sh arguments go after --" >&2; exit 2;;
  esac
done
run_id=""
arguments=("$@")
for ((i = 0; i < ${#arguments[@]} - 1; i++)); do
  [[ ${arguments[$i]} == --run-id ]] && run_id=${arguments[$((i + 1))]}
done
[[ -n "$run_id" ]] || { echo 'Pass --run-id after --' >&2; exit 2; }
[[ -n $exclude ]] && extra+=(--exclude="$exclude")
mkdir -p "$VLN_RUNTIME_ROOT/logs/slurm"
cd -- "$VLN_CODE_ROOT"
sbatch --account="$VLN_SLURM_ACCOUNT" --job-name="vln-$run_id" --gres="gpu:$gpus" \
  --cpus-per-task=$((gpus * cpus)) --mem="$((gpus * mem))G" --time="$time" \
  --output="$VLN_RUNTIME_ROOT/logs/slurm/%x-%j.out" "${extra[@]}" \
  integrations/streamvln/slurm/eval.sbatch "$@"
