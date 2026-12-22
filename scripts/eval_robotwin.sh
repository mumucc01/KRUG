#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../setup_env.sh"
cd "$KRUG_ROOT"
s1="${S1_MODEL:-$RUN_ROOT/stage1/checkpoint_$S1_STEPS.safetensors}"
export CONDITIONING="${CONDITIONING:-${s1%.safetensors}-conditioning.safetensors}"
export KRUG_POLICY="${CHECKPOINT:-$RUN_ROOT/distilling/checkpoint_$W2AD_STEPS.pt}"
export PYTHONPATH="$KRUG_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python -m tools.eval_robotwin "$@"
