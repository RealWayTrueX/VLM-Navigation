#!/bin/bash
# Step-time, crash and renderer diagnostics in one GPU allocation (written for the HPC-M0 failures):
# 1. render-only Habitat benchmarks with the NVIDIA EGL driver and with Mesa llvmpipe (frames saved);
# 2. one instrumented 20-episode evaluation with GPU rendering, sampled for threads, memory, open
#    files, GPU state and Python and native stacks;
# 3. 20-episode evaluations with --renderer llvmpipe, one and three processes per GPU;
# 4. the node's core-dump records and kernel messages.
# Outputs go to $VLN_RUNTIME_ROOT/outputs/diag_<job>; nothing here is a formal run or ever a score.
# Usage: sbatch --account=PROJECT --output=LOG integrations/streamvln/slurm/diagnose.sbatch [MINUTES_PER_EVAL]
#SBATCH --job-name=streamvln-diag
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --time=01:45:00

set -uo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
minutes=${1:-18}
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/activate.sh
vendor=${VLN_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
[[ -f "$vendor" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor"
mesa_vendor=${VLN_MESA_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}
diag="$VLN_RUNTIME_ROOT/outputs/diag_$SLURM_JOB_ID"
mkdir -p "$diag"
started=$(date '+%Y-%m-%d %H:%M:%S')
{
  echo "host=$(hostname) job=$SLURM_JOB_ID started=$started nproc=$(nproc)"
  lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket)'
  ulimit -a
  taskset -cp $$
  cgroup=/sys/fs/cgroup$(cut -d: -f3- /proc/self/cgroup | head -n 1)
  for name in memory.max memory.swap.max pids.max cpu.max cpuset.cpus.effective; do
    echo "$name=$(cat "$cgroup/$name" 2>/dev/null)"
  done
  ls /usr/share/glvnd/egl_vendor.d/
  env | grep -E '^(OMP|MKL|OPENBLAS|NUMBA|TOKENIZERS|SLURM_CPU|SLURM_MEM|CUDA_VISIBLE|LD_PRELOAD|__EGL|__GL)' | sort
  nvidia-smi -q -i 0
} > "$diag/environment.txt" 2>&1

# 1. Rendering and environment steps without the policy model (habitat-sim logs to stdout).
benchmark() {
  local label=$1; shift
  (cd "$VLN_STREAMVLN_ROOT" && python "$VLN_LEGACY_CODE_ROOT/scripts/render_benchmark.py" \
    --habitat-config "$VLN_PROJECT_ROOT/configs/vln_r2r.yaml" --save-frames "$diag/frames_$label" "$@") \
    > "$diag/render_$label.log" 2>&1
  echo "render benchmark $label exit=$?" >> "$diag/environment.txt"
  grep '^{' "$diag/render_$label.log" > "$diag/render_$label.jsonl"
}
benchmark gpu --repeat 3
[[ -f "$mesa_vendor" ]] && __EGL_VENDOR_LIBRARY_FILENAMES="$mesa_vendor" LP_NUM_THREADS=$(nproc) \
  MESA_EXTENSION_OVERRIDE=-GL_KHR_texture_compression_astc_ldr benchmark llvmpipe --gpu -1 --repeat 5

# 2-3. Evaluations, sampled every 15 s with stacks every minute, each stopped after $minutes.
export VLN_DIAG_DIR="$diag" PYTHONFAULTHANDLER=1
export PYTHONPATH="$VLN_LEGACY_CODE_ROOT/scripts/diag_site${PYTHONPATH:+:$PYTHONPATH}"
seen="$diag/eval_pids.txt"
: > "$seen"
evaluate() {
  local label=$1; shift
  bash scripts/run_legacy.sh --foreground --launcher procs --gpus 0 --stage 20 \
    --run-id "diag_${SLURM_JOB_ID}_$label" "$@" > "$diag/eval_$label.log" 2>&1 &
  local eval_pid=$! deadline=$(( SECONDS + minutes * 60 )) tick=0 now pid status cpu
  while kill -0 "$eval_pid" 2>/dev/null && (( SECONDS < deadline )); do
    now=$(date +%H%M%S)
    nvidia-smi -i 0 --format=csv,noheader --query-gpu=utilization.gpu,utilization.memory,memory.used,clocks.gr,clocks.sm,power.draw,temperature.gpu,pstate,clocks_event_reasons.active \
      2>&1 | sed "s/^/$label $now /" >> "$diag/gpu.log"
    for pid in $(pgrep -u "$(id -u)" -f 'streamvln/streamvln_eval.py'); do
      grep -qx "$pid" "$seen" || echo "$pid" >> "$seen"
      status=$(awk '/^(Threads|VmRSS|VmSize):/ {printf "%s%s ", $1, $2}' "/proc/$pid/status" 2>/dev/null)
      cpu=$(awk '{print "utime=" $14 " stime=" $15}' "/proc/$pid/stat" 2>/dev/null)
      echo "$label $now pid=$pid $status fds=$(ls "/proc/$pid/fd" 2>/dev/null | wc -l) $cpu" >> "$diag/proc.log"
      if (( tick % 4 == 0 )); then
        [[ -f "$diag/pystacks_$pid.log" ]] && kill -USR1 "$pid" 2>/dev/null
        timeout 60 eu-stack -p "$pid" -m -n 25 > "$diag/native_${label}_${pid}_$now.txt" 2>&1
        top -b -n 1 -H -p "$pid" 2>&1 | head -n 40 > "$diag/threads_${label}_${pid}_$now.txt"
      fi
    done
    tick=$(( tick + 1 ))
    sleep 15
  done
  if kill -0 "$eval_pid" 2>/dev/null; then
    pkill -TERM -u "$(id -u)" -f 'streamvln/streamvln_eval.py'
  fi
  wait "$eval_pid"
  echo "evaluation $label exit=$? after $(( SECONDS - deadline + minutes * 60 )) s" >> "$diag/environment.txt"
}
evaluate gpu_p1
evaluate llvmpipe_p1 --renderer llvmpipe
evaluate llvmpipe_p3 --renderer llvmpipe --procs-per-gpu 3
python scripts/compare_runs.py "$VLN_RUNTIME_ROOT/outputs/diag_${SLURM_JOB_ID}_llvmpipe_p1" \
  "$VLN_RUNTIME_ROOT/outputs/diag_${SLURM_JOB_ID}_llvmpipe_p3" --output "$diag/llvmpipe_layout_check.json" \
  > /dev/null 2>> "$diag/environment.txt"

# 4. Core dumps and kernel messages for this job's evaluation processes.
{
  coredumpctl list --no-pager --since "$started"
  while read -r pid; do coredumpctl info --no-pager "$pid"; done < "$seen"
} > "$diag/coredumps.txt" 2>&1
dmesg -T 2>&1 | grep -i -E 'nvrm|xid|nvidia|segfault|oom|killed process' | tail -n 200 > "$diag/kernel.txt"
echo "diagnostics in $diag"
