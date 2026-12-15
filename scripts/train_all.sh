#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../setup_env.sh"
cd "$KRUG_ROOT"
# Each phase takes its input from the preceding phase in this run.
for key in DATA OUTPUT CHECKPOINT CONDITIONING STEPS SETTINGS S1_MODEL AQT_MODEL; do
  if [[ -n "${!key:-}" ]]; then
    echo "Unset $key for train_all.sh or use the individual stage scripts." >&2
    exit 2
  fi
done
for stage in stage1 action_query w2ad; do
  bash "scripts/train_${stage}.sh"
done
