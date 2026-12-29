# KRUG environment guide

[Home](../README.md) · [Data format](data.md) · [Training options](#training-options) · [Evaluation options](#evaluation-options)

## Python and CUDA

Use a dedicated Linux environment. Python 3.10 matches the RoboTwin 2.0 setup guide. For training, each process needs a CUDA device that supports BF16. Stage 2b also holds the frozen teacher prefix in memory. Choose a batch size that fits the available device memory.

```bash
conda create -n krug python=3.10 -y
conda activate krug
bash scripts/install_env.sh
source setup_env.sh
python -m krug.training.run --help
```

The [installer](../scripts/install_env.sh) keeps an existing CUDA build of PyTorch 2.7.1. Otherwise it installs the CUDA 12.6 wheel by default. Set `TORCH_INDEX_URL` before installation to select a compatible [PyTorch wheel source](https://pytorch.org/get-started/previous-versions/). The remaining packages are listed in [requirements.txt](../requirements.txt).

The default attention backend uses PyTorch scaled dot-product attention. FlashAttention is optional. To enable it, install a build compatible with the local CUDA and PyTorch versions and set `WAN_DISABLE_FLASH_ATTN=0`. Run `python -m pip check` after changing dependencies.

## Wan assets

Use the native [Wan2.2-TI2V-5B repository](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/main). Keep the names and directory structure shown here.

```text
$WAN_ROOT/
├── diffusion_pytorch_model.safetensors.index.json
├── diffusion_pytorch_model-00001-of-00003.safetensors
├── diffusion_pytorch_model-00002-of-00003.safetensors
├── diffusion_pytorch_model-00003-of-00003.safetensors
├── Wan2.2_VAE.pth
├── models_t5_umt5-xxl-enc-bf16.pth
└── google/
    └── umt5-xxl/
        ├── spiece.model
        ├── tokenizer.json
        └── ...
```

If you already have a consolidated native DiT state dictionary, point `DIT` to its safetensors file. The loader checks tensor names against the [backbone](../krug/models/backbone/config.json). Converted pipelines may use different parameter names.

```bash
source setup_env.sh
bash scripts/prepare_tasks.sh
```

The [task encoder](../tools/encode_tasks.py) computes one attention-mask-weighted mean of the UMT5 tokens for each modality. It stores a 5 × 4096 FP32 tensor named `task_text_features` in `$RUN_ROOT/tasks.safetensors`. The preparation script reuses an existing file. Set `TASK_FEATURES` to a new path to regenerate the table. Per-clip instruction embeddings are separate inputs for [Stage 2](data.md).

## Training options

Set root paths before sourcing [setup_env.sh](../setup_env.sh). Use absolute paths on shared storage for multi-node jobs. When changing a root path, start a fresh shell or update any previously exported child paths too.

| Variable | Default | Purpose |
|---|---|---|
| `NPROC` | `1` | GPU processes per node |
| `NNODES`, `NODE_RANK` | `1`, `0` | Node count and zero-based node index |
| `S1_STEPS`, `AQT_STEPS`, `W2AD_STEPS` | `10000` each | Example update budgets and automatic file selection |
| `GRAD_ACCUM` | `1` | Microbatches per optimizer update |
| `DRY_RUN` | `0` | Set to `1` to inspect the commands |
| `S1_MODEL` | Stage 1 final model | Select a different Stage 1 output |
| `AQT_MODEL` | Stage 2a final model | Select a different action-query model |
| `CONDITIONING` | Derived from Stage 1 | Select the matching conditioning file for Stage 2b training |
| `USE_DEEPSPEED` | `0` | Set to `1` for DeepSpeed ZeRO-1 during Stage 2b |

The base learning rates are 5e-5 for Stage 1 and the Action Expert, and 1e-5 for the RGB video expert in Stage 2b. AdamW uses betas (0.9, 0.95) and weight decay 0.01. Each [configuration](../configs) defines the per-process batch size, save interval, warmup and schedule horizon. The step budgets stop training independently of the schedule horizon. Set `SETTINGS` to a custom JSON file for an individual phase.

### Distributed launch

Run once per node with the same master address, port and shared paths. This example shows a two-node Stage 1 run with eight GPUs per node. Set `MASTER_ADDR` to a reachable rank-zero host on both nodes. Run `prepare_tasks.sh` once before launching any workers.

```bash
source setup_env.sh
export NNODES=2 NPROC=8 MASTER_ADDR=trainer-0 MASTER_PORT=29500
export NODE_RANK=0    # Use 1 on the second node.
bash scripts/train_stage1.sh
```

Use one process per GPU. Run the same launcher on all nodes for each phase. The shell wrapper translates per-node process counts into the total process count used by Accelerate.

Stage 2b updates an FP32 EMA after each successful optimizer step. With standard data parallelism, rank zero holds the moving average. To partition optimizer states and the moving average across workers, install DeepSpeed in your training environment and run `USE_DEEPSPEED=1 bash scripts/train_w2ad.sh`. Use consecutive ZeRO-1 partitions.

### Select an intermediate output

Each training phase writes its last model and periodic snapshots. The files contain model weights only. Choose a new `RUN_ROOT` for an independent run to avoid overwriting outputs.

```bash
source setup_env.sh
export S1_MODEL="$RUN_ROOT/stage1/checkpoint_9000.safetensors"
bash scripts/train_action_query.sh

export AQT_MODEL="$RUN_ROOT/action_query/checkpoint_5000.pt"
bash scripts/train_w2ad.sh
```

Keep `checkpoint_9000-conditioning.safetensors` next to the selected Stage 1 file. The individual launchers also accept `DATA`, `OUTPUT`, `CHECKPOINT` and `STEPS` for per-phase overrides. The all-phases launcher uses shared paths and stage-specific budgets to prevent accidental reuse of the same inputs.

## RoboTwin 2.0

Use the [stable_2.0 branch](https://github.com/RoboTwin-Platform/RoboTwin/tree/stable_2.0). The adapter expects the [Python policy interface](https://robotwin-platform.github.io/doc/usage/deploy-your-policy.html) implemented by `script/eval_policy.py`. A checkout that only provides the XPolicyLab shell runner uses a different interface.

```bash
export ROBOTWIN="$HOME/RoboTwin"
git clone --branch stable_2.0 --single-branch https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN"
```

Follow the [RoboTwin installation and asset guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) for the simulator, rendering dependencies and task assets. The policy runs in the simulator process. Use a Python environment that can import both RoboTwin and KRUG dependencies. Keep one compatible OpenCV distribution in that environment. If the simulator already supplies `cv2`, omit the headless OpenCV entry when installing the policy dependencies.

From the KRUG root, link the policy directory once. If a policy already exists under that name, check it before creating another link.

```bash
source setup_env.sh
ln -s "$KRUG_ROOT/evaluation/robotwin" "$ROBOTWIN/policy/KRUG"
DRY_RUN=1 bash scripts/eval_robotwin.sh adjust_bottle both
```

## Evaluation options

The launcher uses `$RUN_ROOT/distilling/model.pt` by default. Set `CHECKPOINT` to an absolute path to evaluate a downloaded policy or another EMA snapshot. The weights include task conditioning. The Wan VAE, UMT5 encoder and tokenizer load from `VAE`, `T5` and `TOKENIZER`.

```bash
CHECKPOINT="$PWD/weights/KRUG/model.pt" SEED=42 DENOISE_STEPS=10 \
  bash scripts/eval_robotwin.sh adjust_bottle both
```

- `MODEL_CONFIG` selects the policy JSON. By default the loader looks for `model_config.json` beside the checkpoint, then falls back to the [bundled configuration](../configs/model_config.json).
- `SEED` defaults to 42. The adapter selects unseen instructions. The official driver controls the episode count and simulator success checks.
- `DENOISE_STEPS` overrides the 10 inference steps. Both video and action schedules use a shift of 5. The policy uses RGB task ID 0, three views, the instruction and 14 raw joint positions.
- `PROMPT_PREFIX` overrides the instruction prefix in the configuration. Keep it consistent with the training embeddings.
- `LOG_DIR` overrides the parent folder for the per-run summary. The raw simulator output remains under the RoboTwin root.

The [evaluation runner](../tools/eval_robotwin.py) reads the result for the current run only. It converts each task's success fraction to a percentage, writes the row to `tasks.csv` and averages tasks equally within each setting. It stops if a task fails or the simulator does not produce exactly one result. Previously completed rows remain available.
