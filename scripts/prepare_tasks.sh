#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../setup_env.sh"
cd "$KRUG_ROOT"
if [[ -s "$TASK_FEATURES" ]]; then
  echo "Using existing task features at $TASK_FEATURES"
  exit 0
fi
if [[ ! -f "$T5" || ! -d "$TOKENIZER" ]]; then
  echo "Check T5 and TOKENIZER in setup_env.sh" >&2
  exit 1
fi
mkdir -p "$(dirname "$TASK_FEATURES")"
python -m tools.encode_tasks --text-encoder "$T5" --tokenizer "$TOKENIZER" --output "$TASK_FEATURES"
