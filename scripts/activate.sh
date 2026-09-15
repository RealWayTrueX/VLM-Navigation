#!/usr/bin/env bash
# Source this file in a project shell. It does not alter global shell settings.
_vln_code_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$_vln_code_root/.local/paths.env" ]]; then
  source "$_vln_code_root/.local/paths.env"
fi
if [[ -z ${VLN_RUNTIME_ROOT:-} ]]; then
  echo 'Set VLN_RUNTIME_ROOT to an external data directory, or create .local/paths.env.' >&2
  return 2 2>/dev/null || exit 2
fi
export VLN_CODE_ROOT="$_vln_code_root"
export VLN_LEGACY_CODE_ROOT="$VLN_CODE_ROOT/integrations/streamvln"
export VLN_PROJECT_ROOT="$VLN_RUNTIME_ROOT"
export VLN_ENV_PREFIX="${VLN_ENV_PREFIX:-$VLN_RUNTIME_ROOT/envs/streamvln}"
export VLN_STREAMVLN_ROOT="${VLN_STREAMVLN_ROOT:-$VLN_RUNTIME_ROOT/src/StreamVLN}"
export VLN_MODEL_DIR="${VLN_MODEL_DIR:-$VLN_RUNTIME_ROOT/weights/streamvln_v1_3}"
export CONDA_PKGS_DIRS="$VLN_RUNTIME_ROOT/cache/conda"
export CONDA_ENVS_PATH="$VLN_RUNTIME_ROOT/envs"
export PIP_CACHE_DIR="$VLN_RUNTIME_ROOT/cache/pip"
export HF_HOME="$VLN_RUNTIME_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export TORCH_HOME="$VLN_RUNTIME_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$VLN_RUNTIME_ROOT/cache/torch_extensions"
export TRITON_CACHE_DIR="$VLN_RUNTIME_ROOT/cache/triton"
export XDG_CACHE_HOME="$VLN_RUNTIME_ROOT/cache/xdg"
export CUDA_CACHE_PATH="$VLN_RUNTIME_ROOT/cache/cuda"
export TMPDIR="$VLN_RUNTIME_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export PYTHONNOUSERSITE=1
export WANDB_MODE=disabled
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
export CC="${CC:-/usr/bin/gcc}"
export CXX="${CXX:-/usr/bin/g++}"
export MAX_JOBS="${MAX_JOBS:-4}"
export PYTHONPATH="$VLN_CODE_ROOT/src:$VLN_LEGACY_CODE_ROOT/scripts:$VLN_STREAMVLN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${VLN_CONDA_SH:-} ]]; then
  source "$VLN_CONDA_SH"
fi
if [[ -x "$VLN_ENV_PREFIX/bin/python" ]]; then
  if declare -F conda >/dev/null; then
    conda activate "$VLN_ENV_PREFIX"
  else
    export PATH="$VLN_ENV_PREFIX/bin:$PATH"
  fi
fi
unset _vln_code_root
