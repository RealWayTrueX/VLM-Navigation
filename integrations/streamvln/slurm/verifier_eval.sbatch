#!/bin/bash
# StreamVLN evaluations with the stop verifier (SV record) as one Slurm job on one GPU node.
# The verifier service (verifier_server.py, its own environment) and the navigator processes
# share the allocated GPU. Submit with scripts/submit_verifier_slurm.sh, which sets the
# account, resources and log path. Arguments are scripts/run_legacy.sh runs separated by
# '--next'; they run one after another against the same service, so the judge and the
# encoder load once per job. The service's socket and identity are added to every run.
#SBATCH --job-name=streamvln-verifier
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/activate.sh
: "${VLN_VERIFIER_ROOT:?Set VLN_VERIFIER_ROOT in .local/paths.env}"
judge_revision=${VLN_VERIFIER_JUDGE_REVISION:-cc594898137f460bfe9f0759e9844b3ce807cfb5}
vendor=${VLN_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
[[ -f "$vendor" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor"
IFS=',' read -r -a allocated <<< "${CUDA_VISIBLE_DEVICES:?No GPU allocated}"
(( ${#allocated[@]} == 1 )) || { echo 'The verifier job uses exactly one GPU' >&2; exit 2; }
echo "host=$(hostname) job=$SLURM_JOB_ID cuda_visible_devices=$CUDA_VISIBLE_DEVICES cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version --format=csv,noheader

service_dir="$VLN_RUNTIME_ROOT/outputs/verifier_service_$SLURM_JOB_ID"
socket="$VLN_RUNTIME_ROOT/tmp/sv-$SLURM_JOB_ID.sock"
mkdir -p "$service_dir"
# The service runs in its own environment: no evaluation-env preload, paths or offline caches.
env -u LD_PRELOAD -u PYTHONPATH -u CONDA_PREFIX PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_HOME="$VLN_VERIFIER_ROOT/cache/huggingface" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$VLN_VERIFIER_ROOT/env/bin/python" "$VLN_LEGACY_CODE_ROOT/scripts/verifier_server.py" \
  --socket "$socket" --judge "$VLN_VERIFIER_ROOT/weights/Qwen2.5-VL-7B-Instruct" \
  --judge-revision "$judge_revision" \
  --encoder-checkpoint "$VLN_VERIFIER_ROOT/weights/vjepa2_1/vjepa2_1_vitl_dist_vitG_384.pt" \
  --encoder-code "$VLN_VERIFIER_ROOT/src/vjepa2" --device cuda:0 \
  --audit-dir "$service_dir/audit" --identity-out "$service_dir/identity.json" \
  > "$service_dir/service.log" 2>&1 &
server=$!
# GPU memory of every process (service and navigators) once a minute, for the peak-memory endpoint.
(while sleep 60; do
   date -Is
   nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
   nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
 done) > "$service_dir/gpu_memory.log" 2>&1 &
monitor=$!
stop_service() {
  kill "$monitor" 2>/dev/null || true
  kill -TERM "$server" 2>/dev/null && wait "$server" 2>/dev/null || true
}
trap stop_service EXIT
ready=0
for ((attempt = 0; attempt < 120; attempt++)); do
  if [[ -S "$socket" ]] && python "$VLN_LEGACY_CODE_ROOT/scripts/verifier_protocol.py" \
      --socket "$socket" --timeout 1 > "$service_dir/ping.json" 2>/dev/null; then
    ready=1; break
  fi
  kill -0 "$server" 2>/dev/null || break
  sleep 10
done
if [[ $ready != 1 ]]; then
  echo 'Verifier service did not become ready' >&2
  tail -n 40 "$service_dir/service.log" >&2
  exit 3
fi
echo "verifier ready $(date -Is): $(tr -d '\n ' < "$service_dir/ping.json" | head -c 400)"

runs=()
current=()
for argument in "$@"; do
  if [[ $argument == --next ]]; then runs+=("$(printf '%q ' "${current[@]}")"); current=()
  else current+=("$argument"); fi
done
(( ${#current[@]} )) && runs+=("$(printf '%q ' "${current[@]}")")
(( ${#runs[@]} )) || { echo 'No runs given' >&2; exit 2; }
status=0
mark() {  # run boundaries in the service audit log
  python "$VLN_LEGACY_CODE_ROOT/scripts/verifier_protocol.py" --socket "$socket" --timeout 60 \
    --note "$1" > /dev/null 2>&1 || true
}
for run in "${runs[@]}"; do
  eval "arguments=($run)"
  echo "run start $(date -Is): ${arguments[*]}"
  mark "run start ${arguments[*]}"
  code=0
  bash scripts/run_legacy.sh --foreground --launcher procs --gpus 0 \
    --verifier-socket "$socket" --verifier-identity "$service_dir/identity.json" "${arguments[@]}" || code=$?
  echo "run end $(date -Is): exit=$code"
  mark "run end exit=$code ${arguments[*]}"
  (( code == 0 )) || status=$code
  kill -0 "$server" 2>/dev/null || { echo 'Verifier service died; remaining runs skipped' >&2; exit 4; }
done
exit "$status"
