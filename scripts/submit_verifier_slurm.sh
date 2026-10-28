#!/usr/bin/env bash
# Submit StreamVLN runs with the stop-verifier service (integrations/streamvln/slurm/verifier_eval.sbatch).
# Usage: scripts/submit_verifier_slurm.sh [--cpus 12] [--mem 192] [--time 12:00:00] [--dependency SPEC]
#          [--exclude NODES] [--name NAME] -- <run_legacy.sh arguments> [--next <run_legacy.sh arguments> ...]
# One GPU per job. The account (VLN_SLURM_ACCOUNT), the runtime root, the verifier folder
# (VLN_VERIFIER_ROOT) and the default node exclusion (VLN_SLURM_EXCLUDE) come from .local/paths.env.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate.sh"
: "${VLN_SLURM_ACCOUNT:?Set VLN_SLURM_ACCOUNT in .local/paths.env}"
: "${VLN_VERIFIER_ROOT:?Set VLN_VERIFIER_ROOT in .local/paths.env}"
cpus=12
mem=192
time=12:00:00
name=""
exclude=${VLN_SLURM_EXCLUDE:-}
extra=()
while (($#)); do
  case "$1" in
    --cpus) cpus=$2; shift 2;;
    --mem) mem=$2; shift 2;;
    --time) time=$2; shift 2;;
    --dependency) extra+=(--dependency="$2"); shift 2;;
    --exclude) exclude=$2; shift 2;;
    --name) name=$2; shift 2;;
    --) shift; break;;
    *) echo "Unknown option $1; run_legacy.sh arguments go after --" >&2; exit 2;;
  esac
done
(($#)) || { echo 'Pass run_legacy.sh arguments after --' >&2; exit 2; }
if [[ -z $name ]]; then
  arguments=("$@")
  for ((i = 0; i < ${#arguments[@]} - 1; i++)); do
    [[ ${arguments[$i]} == --run-id ]] && { name=${arguments[$((i + 1))]}; break; }
  done
fi
[[ -n $name ]] || { echo 'Pass --name or a --run-id' >&2; exit 2; }
[[ -n $exclude ]] && extra+=(--exclude="$exclude")
mkdir -p "$VLN_RUNTIME_ROOT/logs/slurm"
cd -- "$VLN_CODE_ROOT"
sbatch --account="$VLN_SLURM_ACCOUNT" --job-name="sv-$name" --gres=gpu:1 \
  --cpus-per-task="$cpus" --mem="${mem}G" --time="$time" \
  --output="$VLN_RUNTIME_ROOT/logs/slurm/%x-%j.out" "${extra[@]}" \
  integrations/streamvln/slurm/verifier_eval.sbatch "$@"
