#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/activate_project.sh"
if ! declare -F conda >/dev/null; then
  echo 'Full environment setup needs VLN_CONDA_SH pointing to your existing Conda etc/profile.d/conda.sh.' >&2
  exit 2
fi
python "$(dirname "${BASH_SOURCE[0]}")/../../../scripts/bootstrap_legacy.py"
test -w "$VLN_PROJECT_ROOT"
exec 9>"$VLN_PROJECT_ROOT/logs/setup.lock"
flock -n 9 || { echo 'Another setup process is active'; exit 1; }
df -h / "$VLN_PROJECT_ROOT"
echo 'After this child process exits, source scripts/activate.sh again in your parent shell.'
if [ ! -x "$VLN_ENV_PREFIX/bin/python" ]; then
  conda create --prefix "$VLN_ENV_PREFIX" python=3.9 pip=24.0 setuptools=69.5.1 wheel=0.43.0 -y
fi
conda activate "$VLN_ENV_PREFIX"
if ! python -c 'import habitat_sim; assert habitat_sim.__version__ == "0.2.4"' >/dev/null 2>&1; then
  # 1.26.1 is absent from current Conda metadata; pip pins it below.
  conda install --prefix "$VLN_ENV_PREFIX" habitat-sim=0.2.4 withbullet headless 'numpy<2' -c conda-forge -c aihabitat -y
fi
python -m pip install -c "$VLN_PROJECT_ROOT/configs/constraints.txt" torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -c "$VLN_PROJECT_ROOT/configs/constraints.txt" -r "$VLN_PROJECT_ROOT/configs/requirements-inference.txt" -e "$VLN_PROJECT_ROOT/src/habitat-lab/habitat-lab" -e "$VLN_PROJECT_ROOT/src/habitat-lab/habitat-baselines"
python -m pip install -c "$VLN_PROJECT_ROOT/configs/constraints.txt" flash-attn==2.6.3 --no-build-isolation
python -m pip check
python -m pip freeze > "$VLN_PROJECT_ROOT/configs/pip-freeze.txt"
conda list --explicit > "$VLN_PROJECT_ROOT/configs/conda-explicit.txt"
conda env export --prefix "$VLN_ENV_PREFIX" > "$VLN_PROJECT_ROOT/configs/environment.yml"
df -h / "$VLN_PROJECT_ROOT"
