#!/usr/bin/env bash
set -euo pipefail

idle_seconds=180
poll_seconds=15
utilization_threshold=5
minimum_free_mib=22500
gpu_list=0,1
run_id=g1_full_current
memory_mode=current

while [[ $# -gt 0 ]]; do
  case "$1" in
    --idle-seconds) idle_seconds=$2; shift 2 ;;
    --poll-seconds) poll_seconds=$2; shift 2 ;;
    --utilization-threshold) utilization_threshold=$2; shift 2 ;;
    --minimum-free-mib) minimum_free_mib=$2; shift 2 ;;
    --gpus) gpu_list=$2; shift 2 ;;
    --run-id) run_id=$2; shift 2 ;;
    --memory-mode) memory_mode=$2; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo_root/scripts/activate.sh"

if pgrep -f "run_eval.sh --stage full --run-id $run_id" >/dev/null ||
   pgrep -f "streamvln_eval.py.*--output_path .*$run_id" >/dev/null; then
  echo "Refusing to start duplicate run: $run_id"
  exit 0
fi

required_gpu_count=$(tr ',' '\n' <<< "$gpu_list" | sed '/^[[:space:]]*$/d' | wc -l)
low_since=''

while true; do
  mapfile -t gpu_rows < <(
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
      --format=csv,noheader,nounits
  )
  all_ready=true
  snapshot=""

  for gpu_row in "${gpu_rows[@]}"; do
    IFS=, read -r gpu_index gpu_utilization memory_used memory_total <<< "$gpu_row"
    free_memory=$((memory_total - memory_used))
    snapshot+="gpu=$gpu_index util=${gpu_utilization}% free=${free_memory}MiB; "
    if (( gpu_utilization > utilization_threshold || free_memory < minimum_free_mib )); then
      all_ready=false
    fi
  done

  if (( ${#gpu_rows[@]} < required_gpu_count )); then
    all_ready=false
  fi

  now=$(date +%s)
  if [[ "$all_ready" == true ]]; then
    if [[ -z "$low_since" ]]; then
      low_since=$now
    fi
    ready_for=$((now - low_since))
    echo "$(date -Is) READY ${ready_for}/${idle_seconds}s $snapshot"
    if (( ready_for >= idle_seconds )); then
      break
    fi
  else
    low_since=''
    echo "$(date -Is) WAIT $snapshot"
  fi
  sleep "$poll_seconds"
done

echo "$(date -Is) START $run_id mode=$memory_mode gpus=$gpu_list resume=true"
cd "$repo_root"
exec bash scripts/run_legacy.sh \
  --stage full \
  --run-id "$run_id" \
  --gpus "$gpu_list" \
  --memory-mode "$memory_mode" \
  --resume \
  --foreground
