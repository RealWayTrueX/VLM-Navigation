#!/bin/bash
# CVPR memory study, second navigator: one shard of R2R-CE val-unseen with the released LightNav-0 under one memory
# condition (../memory_conditions.py), run as LightNav-0's scripts/eval_habitat.sh runs a shard: its environment
# server and its evaluation client on one GPU. The client runs a copy of LightNav-0's repository with
# ../samples_memory.patch applied; mode "standard" is LightNav-0's own code path.
# Usage (from the repository root): sbatch --account=PROJECT --output=LOG integrations/lightnav/slurm/memory_part.sbatch \
#        MODE SPLIT_ID SPLIT_NUM RUN_NAME [EPISODES]
# Needs LIGHTNAV_ROOT (repo-mem, env_habitat, env_client, checkpoints/LightNav-0, data; read-only is enough), VLN_SCENES_DIR,
# and LIGHTNAV_OUTPUTS (a writable folder; default LIGHTNAV_ROOT/outputs). See doc/cvpr_memory_runbook.md.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -uo pipefail
mode=${1:?memory mode}; id=${2:?split id}; num=${3:?split num}; name=${4:?run name}; episodes=${5:--1}
F=${LIGHTNAV_ROOT:?set LIGHTNAV_ROOT}; R=$F/repo-mem; O=${LIGHTNAV_OUTPUTS:-$F/outputs}/$name/shard_$id
mem=${SLURM_SUBMIT_DIR:?submit from the repository root}/integrations/lightnav
mkdir -p "$O" "$O/.ready"
vendor=/usr/share/glvnd/egl_vendor.d/10_nvidia.json; [[ -f $vendor ]] && export __EGL_VENDOR_LIBRARY_FILENAMES=$vendor
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet GLOG_minloglevel=2 HF_HUB_OFFLINE=1
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=${CUDA_VISIBLE_DEVICES:-} cpus=$(nproc) start=$(date -Is) mode=$mode seed=${LIGHTNAV_MEMORY_SEED:-0}"
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
git -C "$R" log -1 --format='repo %H'
sha256sum "$R/src/lightnav/inference/samples.py" "$mem/memory_conditions.py" | sed "s|  .*/|  |"
# The client must import the patched copy, not the installed LightNav-0 package.
PYTHONPATH=$R/src:$mem $F/env_client/bin/python -c 'import lightnav.inference.samples as s, memory_conditions as m; print("imports", s.__file__, m.__file__)' \
  | grep -q "repo-mem/src/lightnav/inference/samples.py" || { echo 'the client would not import the patched samples.py'; exit 4; }
port=$(( 20000 + SLURM_JOB_ID % 20000 ))
HABITAT_SIM_GPU_ID=0 PYTHONUNBUFFERED=1 PYTHONPATH=$R/habitat_server LD_LIBRARY_PATH=$F/env_habitat/lib \
  $F/env_habitat/bin/python -m lightnav_habitat.serve --task vlnce --config $R/habitat_server/configs/vlnce_r2r.yaml --max-steps 500 \
  --split val_unseen --data-path $F/data/datasets/r2r --scenes-dir "${VLN_SCENES_DIR:?set VLN_SCENES_DIR}" \
  --port $port --split-id $id --split-num $num --ready-file $O/.ready/server.ready > $O/server.log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null' EXIT
for ((t = 0; t < 300; t++)); do [[ -f $O/.ready/server.ready ]] && break; kill -0 $server 2>/dev/null || { echo 'server died'; tail -20 $O/server.log; exit 3; }; sleep 3; done
[[ -f $O/.ready/server.ready ]] || { echo 'server not ready'; tail -20 $O/server.log; exit 3; }
echo "server ready $(date -Is)"
LIGHTNAV_MEMORY_MODE=$mode LIGHTNAV_MEMORY_SEED=${LIGHTNAV_MEMORY_SEED:-0} PYTHONUNBUFFERED=1 PYTHONPATH=$R/src:$mem \
  LD_LIBRARY_PATH=$(echo $F/env_client/lib/python3.11/site-packages/nvidia/*/lib | tr ' ' ':') \
  $F/env_client/bin/python -m lightnav.cli.eval_habitat --model_path $F/checkpoints/LightNav-0 --backend vllm_local --episodes $episodes \
  --max_steps 500 --gpu_memory_utilization ${LN_GPU_MEM:-0.65} --server tcp://localhost:$port --output_dir $O > $O/client.log 2>&1
code=$?
echo "client exit $code at $(date -Is)"; tail -5 $O/client.log | cut -c1-200; wc -l $O/results.jsonl 2>/dev/null
exit $code
