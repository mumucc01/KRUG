#!/usr/bin/env bash
# Source this file from Bash. Override paths before sourcing, using absolute paths.
export KRUG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_ROOT="${DATA_ROOT:-$KRUG_ROOT/data}"
export WAN_ROOT="${WAN_ROOT:-$KRUG_ROOT/weights/Wan2.2-TI2V-5B}"
export RUN_ROOT="${RUN_ROOT:-$KRUG_ROOT/runs}"
export ROBOTWIN="${ROBOTWIN:-$KRUG_ROOT/../RoboTwin}"

export VAE="${VAE:-$WAN_ROOT/Wan2.2_VAE.pth}"
export T5="${T5:-$WAN_ROOT/models_t5_umt5-xxl-enc-bf16.pth}"
export TOKENIZER="${TOKENIZER:-$WAN_ROOT/google/umt5-xxl}"
export DIT="${DIT:-$WAN_ROOT/diffusion_pytorch_model.safetensors.index.json}"
export TASK_FEATURES="${TASK_FEATURES:-$RUN_ROOT/tasks.safetensors}"
export WAN_DISABLE_FLASH_ATTN="${WAN_DISABLE_FLASH_ATTN:-1}"

# Example training budgets. Each phase saves a final model at its last update.
export S1_STEPS="${S1_STEPS:-22500}"
export AQT_STEPS="${AQT_STEPS:-50000}"
export W2AD_STEPS="${W2AD_STEPS:-50000}"
export NPROC="${NPROC:-1}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
