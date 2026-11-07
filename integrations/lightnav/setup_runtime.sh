#!/bin/bash
# Builds the LightNav-0 runtime of the CVPR memory study in LIGHTNAV_ROOT, as the LN-R record built it, from public
# sources only: LightNav-0's repository at the pinned commit (repo), a copy with samples_memory.patch applied
# (repo-mem), its two environments as its docs/GETTING_STARTED.md describes (micromamba in place of conda), the
# checkpoint at the pinned revision, and the data folder: the official R2R-CE v1-3 val-unseen episodes (checked by
# SHA-256) and the ground-truth file that only LightNav-0's NDTW measure reads, here with each episode's reference
# path. The Matterport3D scenes are not downloaded: they need your own licence (doc/cvpr_memory_runbook.md); the
# script only checks that VLN_SCENES_DIR holds the 11 val-unseen houses.
# Run on a login node with internet access; about an hour, plus the 9 GB checkpoint.
# Usage: LIGHTNAV_ROOT=DIR MICROMAMBA=BIN VLN_SCENES_DIR=DIR bash integrations/lightnav/setup_runtime.sh
set -uo pipefail
F=${LIGHTNAV_ROOT:?}; MM=${MICROMAMBA:?path of a micromamba binary}; SCENES=${VLN_SCENES_DIR:?folder holding mp3d/<house>/<house>.glb}
COMMIT=3015508b70fb6e30bbd66701e94c9b916dcb8df8; WEIGHTS=826dc5fbfa37afa8293d2e336d329b6ffc0bfb64
# The official R2R-CE v1-3 annotations (jacobkrantz.github.io/vlnce/data), as integrations/streamvln/scripts/prepare_data.py fetches them.
ARCHIVE_URL='https://drive.usercontent.google.com/download?id=1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm&export=download&confirm=t'
EPISODES_SHA256=d173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8
HOUSES='2azQ1b91cZZ 8194nk5LbLH EU6Fwq7SyZv QUCTc6BB5sX TbHJrupSAjP X7HyMhZNoso Z6MFQCViBuw oLBMNvg9in8 pLe4wQe7qrG x8F5xyUWy9e zsNo4HB9uLZ'
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$F/micromamba} PIP_NO_INPUT=1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p "$F/checkpoints" "$F/data/datasets/r2r/val_unseen" "$F/data/archives" "$F/outputs"
missing=0; for h in $HOUSES; do [[ -f $SCENES/mp3d/$h/$h.glb ]] || { echo "missing scene $h"; missing=1; }; done
[[ $missing == 0 ]] || { echo 'VLN_SCENES_DIR lacks val-unseen houses; download the Matterport3D habitat scenes first'; exit 2; }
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
python3 - "$ARCHIVE_URL" "$F/data/archives/R2R_VLNCE_v1-3.zip" "$F/data/datasets/r2r/val_unseen" "$EPISODES_SHA256" <<'PY'
import gzip, hashlib, json, os, shutil, sys, urllib.request, zipfile
url, archive, d, expected = sys.argv[1:5]
if not os.path.exists(archive):
    with urllib.request.urlopen(url, timeout=120) as response, open(archive + '.incomplete', 'wb') as out:
        shutil.copyfileobj(response, out, 8 << 20)
    if not zipfile.is_zipfile(archive + '.incomplete'):
        sys.exit('Google Drive did not return a ZIP archive; download R2R_VLNCE_v1-3.zip by hand into ' + archive)
    os.replace(archive + '.incomplete', archive)
with zipfile.ZipFile(archive) as package:
    name, = [n for n in package.namelist() if n.endswith('/val_unseen/val_unseen.json.gz')]
    payload = package.read(name)
if hashlib.sha256(payload).hexdigest() != expected:
    sys.exit('val_unseen.json.gz differs from the episodes of this project')
with open(f'{d}/val_unseen.json.gz', 'wb') as out:
    out.write(payload)
eps = json.loads(gzip.decompress(payload))['episodes']
gt = {str(e['episode_id']): {'locations': e['reference_path'], 'forward_steps': 0, 'actions': []} for e in eps}
with gzip.open(f'{d}/val_unseen_gt.json.gz', 'wt') as f:
    json.dump(gt, f)
print(len(gt), 'episodes')
PY
log done
