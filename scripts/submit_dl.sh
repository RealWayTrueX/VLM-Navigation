#!/usr/bin/env bash
# Submit jobs of the DAgger round (integrations/streamvln/slurm/dl_task.sbatch).
# Usage: scripts/submit_dl.sh [--gpus 1] [--cpus 12] [--mem 192] [--time 01:00:00] [--dependency SPEC]
#          [--exclude NODES] --name NAME -- <dl_task.sbatch arguments>
# One GPU per job unless --gpus asks for more on one node (DL2-T); --cpus and --mem are per job. The account
# (VLN_SLURM_ACCOUNT), the runtime root and the default node exclusion (VLN_SLURM_EXCLUDE) come from
# .local/paths.env, as for scripts/submit_verifier_slurm.sh.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate.sh"
: "${VLN_SLURM_ACCOUNT:?Set VLN_SLURM_ACCOUNT in .local/paths.env}"
gpus=1
cpus=12
mem=192
time=01:00:00
name=""
exclude=${VLN_SLURM_EXCLUDE:-}
extra=()
while (($#)); do
  case "$1" in
    --gpus) gpus=$2; shift 2;;
    --cpus) cpus=$2; shift 2;;
    --mem) mem=$2; shift 2;;
    --time) time=$2; shift 2;;
    --dependency) extra+=(--dependency="$2"); shift 2;;
    --exclude) exclude=$2; shift 2;;
    --name) name=$2; shift 2;;
    --) shift; break;;
    *) echo "Unknown option $1; dl_task.sbatch arguments go after --" >&2; exit 2;;
  esac
done
(($#)) || { echo 'Pass dl_task.sbatch arguments after --' >&2; exit 2; }
[[ -n $name ]] || { echo 'Pass --name' >&2; exit 2; }
[[ -n $exclude ]] && extra+=(--exclude="$exclude")
mkdir -p "$VLN_RUNTIME_ROOT/logs/slurm"
cd -- "$VLN_CODE_ROOT"
sbatch --account="$VLN_SLURM_ACCOUNT" --job-name="dl-$name" --gres=gpu:"$gpus" \
  --cpus-per-task="$cpus" --mem="${mem}G" --time="$time" \
  --output="$VLN_RUNTIME_ROOT/logs/slurm/%x-%j.out" "${extra[@]}" \
  integrations/streamvln/slurm/dl_task.sbatch "$@"
