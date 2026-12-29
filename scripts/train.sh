#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../setup_env.sh"
cd "$KRUG_ROOT"
stage="${1:?Choose stage1, action_query or distilling}"
s1="${S1_MODEL:-$RUN_ROOT/stage1/checkpoint_$S1_STEPS.safetensors}"
extra=()
case "$stage" in
  stage1)
    steps=$S1_STEPS
    input=$DIT
    condition=$TASK_FEATURES
    extra=(--text-encoder "$T5" --tokenizer "$TOKENIZER")
    ;;
  action_query)
    steps=$AQT_STEPS
    input=$s1
    condition=${CHECKPOINT:-$input}
    ;;
  distilling)
    steps=$W2AD_STEPS
    input="${AQT_MODEL:-$RUN_ROOT/action_query/checkpoint_$AQT_STEPS.pt}"
    condition="${s1%.safetensors}-conditioning.safetensors"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
data="${DATA:-$DATA_ROOT/$stage.jsonl}"
output="${OUTPUT:-$RUN_ROOT/$stage}"
input="${CHECKPOINT:-$input}"
if [[ $stage != action_query ]]; then condition="${CONDITIONING:-$condition}"; fi
steps="${STEPS:-$steps}"
settings="${SETTINGS:-$KRUG_ROOT/configs/$stage.json}"
for n in "$NPROC" "$NNODES" "$steps"; do
  [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "Counts must be positive integers" >&2; exit 2; }
done
[[ $NODE_RANK =~ ^(0|[1-9][0-9]*)$ && $NODE_RANK -lt $NNODES ]] || { echo "Invalid NODE_RANK" >&2; exit 2; }
world=$((NPROC * NNODES))
dist=(--num_machines "$NNODES" --num_processes "$world" --mixed_precision bf16)
if [[ $stage == distilling && ${USE_DEEPSPEED:-0} == 1 ]]; then
  dist+=(--use_deepspeed --zero_stage 1 --gradient_accumulation_steps "${GRAD_ACCUM:-1}")
elif ((world > 1)); then
  dist+=(--multi_gpu)
fi
if ((NNODES > 1)); then
  dist+=(--machine_rank "$NODE_RANK" --main_process_ip "${MASTER_ADDR:?Set the rank 0 address}"
         --main_process_port "${MASTER_PORT:-29500}")
fi
cmd=(accelerate launch "${dist[@]}" -m krug.training.run
     --stage "$stage" --dataset-path "$data" --checkpoint "$input" --vae "$VAE"
     --task-conditioning "$condition" --training-settings "$settings"
     --output "$output" --max-steps "$steps" --gradient-accumulation "${GRAD_ACCUM:-1}")
if [[ $stage == stage1 ]]; then cmd+=("${extra[@]}"); fi
printf '%q ' "${cmd[@]}"; echo
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
for file in "$data" "$input" "$condition" "$VAE" "$settings"; do
  [[ -s $file ]] || { echo "Missing or empty input: $file" >&2; exit 1; }
done
if [[ $stage == stage1 && ( ! -s $T5 || ! -d $TOKENIZER ) ]]; then
  echo "Check T5 and TOKENIZER" >&2
  exit 1
fi
exec "${cmd[@]}"
