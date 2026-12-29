#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../setup_env.sh"
cd "$KRUG_ROOT"
export KRUG_POLICY="${CHECKPOINT:-${KRUG_POLICY:-$RUN_ROOT/distilling/model.pt}}"
export PYTHONPATH="$KRUG_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python -m tools.eval_robotwin "$@"
