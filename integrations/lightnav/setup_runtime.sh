#!/bin/bash
# Builds the LightNav-0 runtime of the CVPR memory study in LIGHTNAV_ROOT, as the LN-R record built it: LightNav-0's
# repository at the pinned commit (repo), a copy with samples_memory.patch applied (repo-mem), its two environments as
# its docs/GETTING_STARTED.md describes (micromamba in place of conda), the checkpoint at the pinned revision, and the
# data folder (the R2R-CE val-unseen episodes, and the ground-truth file that only its NDTW measure reads, here with each
# episode's reference path). Only needed without read access to a runtime built this way (doc/cvpr_memory_runbook.md).
# Run on a login node with internet access; the environments take about an hour.
# Usage: LIGHTNAV_ROOT=DIR MICROMAMBA=BIN R2R_VAL_UNSEEN=FILE bash integrations/lightnav/setup_runtime.sh
set -uo pipefail
F=${LIGHTNAV_ROOT:?}; MM=${MICROMAMBA:?path of a micromamba binary}; EPISODES=${R2R_VAL_UNSEEN:?the R2R-CE val_unseen.json.gz}
COMMIT=3015508b70fb6e30bbd66701e94c9b916dcb8df8; WEIGHTS=826dc5fbfa37afa8293d2e336d329b6ffc0bfb64
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$F/micromamba} PIP_NO_INPUT=1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p "$F/checkpoints" "$F/data/datasets/r2r/val_unseen" "$F/outputs"
[[ -d $F/repo ]] || git clone -q https://github.com/lightorigins/LightNav-0 "$F/repo" || exit 1
git -C "$F/repo" checkout -q $COMMIT || exit 1
if [[ ! -d $F/repo-mem ]]; then
  git clone -q "$F/repo" "$F/repo-mem" && git -C "$F/repo-mem" checkout -q $COMMIT \
    && git -C "$F/repo-mem" apply "$here/samples_memory.patch" || exit 1
fi
cd "$F/repo" || exit 1
log 'habitat environment'
$MM create -y -q -p $F/env_habitat -f habitat_server/environment.yml < /dev/null 2>&1 | tail -3
$F/env_habitat/bin/pip install -q --no-deps "habitat-lab==0.3.20231024" 2>&1 | tail -1
$F/env_habitat/bin/pip install -q --force-reinstall "numpy>=1.20,<1.24" 2>&1 | tail -1
$F/env_habitat/bin/pip install -q -e habitat_server 2>&1 | tail -1
$F/env_habitat/bin/pip list 2>/dev/null | grep -i -E '^(habitat|numpy |gym |hydra-core|omegaconf)' | tr -s ' '
log 'client environment'
$MM create -y -q -p $F/env_client -c conda-forge python=3.11 pip < /dev/null 2>&1 | tail -2
$F/env_client/bin/pip install -q -e ".[vllm,video,habitat]" 2>&1 | tail -2
$F/env_client/bin/pip list 2>/dev/null | grep -i -E '^(torch |torchvision|transformers |vllm |lightnav|huggingface)' | tr -s ' '
log 'checkpoint'
$F/env_client/bin/hf download LightOriginsHQ/LightNav-0 --revision $WEIGHTS --local-dir $F/checkpoints/LightNav-0 2>&1 | tail -1 | cut -c1-200
log 'data'
python3 - "$EPISODES" "$F/data/datasets/r2r/val_unseen" <<'PY'
import gzip, json, os, sys
src, d = os.path.abspath(sys.argv[1]), sys.argv[2]
if not os.path.lexists(f'{d}/val_unseen.json.gz'):
    os.symlink(src, f'{d}/val_unseen.json.gz')
eps = json.load(gzip.open(src))['episodes']
gt = {str(e['episode_id']): {'locations': e['reference_path'], 'forward_steps': 0, 'actions': []} for e in eps}
with gzip.open(f'{d}/val_unseen_gt.json.gz', 'wt') as f:
    json.dump(gt, f)
print(len(gt), 'episodes')
PY
log done
