#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/activate.sh"
exec bash "$VLN_LEGACY_CODE_ROOT/scripts/run_eval.sh" "$@"
