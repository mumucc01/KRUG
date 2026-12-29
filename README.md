<h1 align="center">KRUG</h1>

<p align="center"><strong>Distilling World Understanding from Video Generators for Robot Control</strong></p>

<p align="center">
  Zhijing Cheng · Xuancheng Zhang · Jizhe Wang · Qianying Tang · Xuetao Liu · Yu Liu · Xun Yang
</p>

<p align="center">
  <a href="https://mumucc01.github.io/KRUG/"><strong>Project&nbsp;Page</strong></a> |
  <a href="https://huggingface.co/mumucc1/KRUG"><strong>Model</strong></a> |
  <a href="#data-preparation"><strong>Dataset</strong></a>&nbsp;<sup>Coming&nbsp;soon</sup> |
  <a href="https://arxiv.org/pdf/2612.34092"><strong>arXiv</strong></a>
</p>

### Release status

<img src="docs/images/checked.svg" alt="Complete" width="16" height="16" align="absmiddle"> Code repository released<br>
<img src="docs/images/checked.svg" alt="Complete" width="16" height="16" align="absmiddle"> Project page published<br>
<img src="docs/images/checked.svg" alt="Complete" width="16" height="16" align="absmiddle"> <a href="https://huggingface.co/mumucc1/KRUG/tree/main">Model weights on Hugging Face</a><br>
<img src="docs/images/unchecked.svg" alt="Pending" width="16" height="16" align="absmiddle"> Dataset on Hugging Face

### Overview

**KRUG** teaches a video generator to predict depth, surface normals, segmentation and optical flow. During training, the same action queries retrieve features from a multimodal teacher and an RGB student. **World-to-Action Distillation (W2AD)** aligns those features so the deployed policy can use RGB as its only visual input.

<p align="center">
  <img src="docs/images/overview.png" width="840" alt="An expert predicts four auxiliary modalities. Distillation transfers their information to a jointly trained RGB video generator and action expert.">
</p>

### Results

The paper reports the following average task success rates. This repository provides training scripts and a RoboTwin 2.0 evaluation adapter.

| RoboTwin 2.0 · Clean | RoboTwin 2.0 · Randomized | DexJoCo · rand-obj | Galaxea R1 Lite · 5 tasks |
|:---:|:---:|:---:|:---:|
| **92.76%** | **91.82%** | **60.4%** | **76%** |

![Real robot, RoboTwin and DexJoCo rollouts from the paper](docs/images/rollouts.png)

## Project structure

```text
KRUG/
├── krug/
│   ├── models/              # World experts, Action Expert and W2AD
│   ├── training/            # Data loader, training loop and model export
│   ├── wan/                 # Video backbone and VAE
│   └── utils/               # Feature readout and flow schedules
├── configs/                 # Training settings and RGB policy configuration
├── evaluation/robotwin/     # RGB policy adapter for RoboTwin 2.0
├── scripts/                 # Installation, training and evaluation launchers
├── tools/                   # Task text encoding and evaluation summaries
├── docs/                    # Environment and data guides
├── requirements.txt
└── setup_env.sh
```

## Setup

### 1. Install the environment

Use Linux and a CUDA GPU with BF16 support. Run the following commands from the repository root. The [environment guide](docs/environment.md) covers PyTorch wheels, multi-node training and simulator dependencies.

```bash
conda create -n krug python=3.10 -y
conda activate krug
bash scripts/install_env.sh
```

### 2. Configure paths

[setup_env.sh](setup_env.sh) defaults to `data/`, `weights/Wan2.2-TI2V-5B/` and `runs/` under the repository root. To use other locations, set these variables before sourcing the file.

```bash
export DATA_ROOT="$PWD/data"
export WAN_ROOT="$PWD/weights/Wan2.2-TI2V-5B"
export RUN_ROOT="$PWD/runs"
source setup_env.sh
```

### 3. Prepare the video backbone

Place the original [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/main) files under `$WAN_ROOT`. Keep the native shard index, VAE, UMT5 encoder and tokenizer together as shown in the [asset layout](docs/environment.md#wan-assets). Encode the five modality prompts once before training.

```bash
bash scripts/prepare_tasks.sh
```

## Data preparation

The KRUG dataset will be released on Hugging Face.

Create one JSONL manifest per phase. Each row names a local safetensors clip and its target modality. See [the data guide](docs/data.md) for the exact tensor keys, temporal sampling and camera layout.

```text
data/
├── stage1.jsonl            # Single-view video and language instructions
├── action_query.jsonl      # Multimodal targets with robot states and actions
├── distilling.jsonl        # Paired multimodal clips and RGB-only clips
└── clips/
    ├── 00001.safetensors
    └── ...
```

A depth example in `stage1.jsonl` looks like this.

```json
{"file":"clips/00001.safetensors","modality_id":1,"instruction":"Place the cup on the coaster."}
```

The loader expects prepared clips. Raw video annotation and benchmark data collection are separate preprocessing steps.

## Training

Download [model.pt](https://huggingface.co/mumucc1/KRUG/resolve/main/model.pt) and [model_config.json](https://huggingface.co/mumucc1/KRUG/resolve/main/model_config.json) from [Hugging Face](https://huggingface.co/mumucc1/KRUG) into `weights/KRUG/` for [RoboTwin evaluation](#robotwin-evaluation).

The paper has two stages. Stage 2 runs in two phases, so there are **three launchers**. Each reads the preceding phase's local output automatically.

| Phase | What updates | Losses | Settings |
|---|---|---|---|
| 1 · World understanding | Video expert and task projection | Target video flow matching | [stage1.json](configs/stage1.json) |
| 2a · Action-query tuning | Action Expert | Video and action flow matching | [action_query.json](configs/action_query.json) |
| 2b · W2AD | RGB student and Action Expert | RGB, action and feature alignment | [distilling.json](configs/distilling.json) |

Stage 2b uses feature alignment on paired clips. RGB-only batches use the RGB and action losses. During training, the student drops the encoded state with probability 0.5 per sample and masks action self-attention keys and values with probability 0.1 per batch. The exported policy uses an exponential moving average (EMA) with decay 0.999.

### Run all three phases

```bash
source setup_env.sh
export NPROC=8                  # GPUs per node
DRY_RUN=1 bash scripts/train_all.sh
bash scripts/train_all.sh
```

The first command with `DRY_RUN=1` prints the launch commands without loading models or starting training. The second runs all three phases in sequence.

### Run one phase at a time

Use these commands when training phases on different machines or selecting an intermediate model. The step counts below are example budgets. All phases must share the same run directory.

```bash
source setup_env.sh
export NPROC=8
export S1_STEPS=10000 AQT_STEPS=10000 W2AD_STEPS=10000

# Stage 1 · Learn five video targets from modality instructions.
bash scripts/train_stage1.sh

# Stage 2a · Freeze the world expert and tune action queries.
bash scripts/train_action_query.sh

# Stage 2b · Distill auxiliary knowledge into the RGB policy.
bash scripts/train_w2ad.sh
```

The Stage 1 export contains the backbone and a companion file with task conditioning. Keep both files together. Stage 2a reads the combined model. Stage 2b reads the tuned model and its matching Stage 1 conditioning. The final EMA policy is saved to `$RUN_ROOT/distilling/model.pt`.

To use the [policy configuration](configs/model_config.json) for Stage 2b, run the following command after action-query tuning. The JSON supplies the optimizer, dropout, EMA and loss settings. The launcher takes other defaults from `configs/distilling.json`. Set your own training budget with `W2AD_STEPS`.

```bash
SETTINGS="$PWD/weights/KRUG/model_config.json" bash scripts/train_w2ad.sh
```

See [training options](docs/environment.md#training-options) for custom paths, learning rates and distributed training.

## RoboTwin evaluation

Use the [RoboTwin 2.0 stable branch](https://github.com/RoboTwin-Platform/RoboTwin/tree/stable_2.0) with the [simulator and assets installed](docs/environment.md#robotwin-20). The policy takes three RGB views, the current joint positions and an instruction. It predicts 16 joint-position targets per call. Inference uses the student and Action Expert without the teacher.

### Connect the policy once

```bash
export ROBOTWIN="$HOME/RoboTwin"
source setup_env.sh
ln -s "$KRUG_ROOT/evaluation/robotwin" "$ROBOTWIN/policy/KRUG"
```

### Evaluate one task

For a downloaded policy, put `model.pt` and [model_config.json](configs/model_config.json) in the same directory and set `CHECKPOINT` to the absolute path of `model.pt`. Inference also requires the Wan VAE, UMT5 encoder and tokenizer. You can skip task encoding and all training steps.

```bash
# Omit this export to use the local training output.
export CHECKPOINT="$PWD/weights/KRUG/model.pt"
bash scripts/eval_robotwin.sh adjust_bottle demo_clean
bash scripts/eval_robotwin.sh adjust_bottle demo_randomized
```

### Evaluate all 50 tasks

```bash
SEED=42 bash scripts/eval_robotwin.sh all both
```

Use `both` for both settings or choose one setting to shorten the run. The launcher evaluates tasks sequentially and writes each result as it completes.

| File under `$RUN_ROOT/eval/<run_id>/` | Contents |
|---|---|
| `tasks.csv` | One row per task and setting, including the seed and success rate (%) |
| `summary.json` | Number of tasks and mean success rate (%) for each completed setting |

The simulator also keeps its original episode outputs under `$ROBOTWIN/eval_result/`. The [evaluation guide](docs/environment.md#evaluation-options) explains how to select a different locally trained policy.

## Acknowledgments

We thank the authors of [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Motus](https://github.com/thu-ml/Motus), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) and [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) for their work. See [third-party notices](THIRD_PARTY.md) for source attribution.

## Citation

```bibtex
@misc{cheng2026distillingworldunderstandingvideo,
  title={Distilling World Understanding from Video Generators for Robot Control},
  author={Zhijing Cheng and Xuancheng Zhang and Jizhe Wang and Qianying Tang and Xuetao Liu and Yu Liu and Xun Yang},
  year={2026},
  eprint={2612.34092},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.34092},
}
```
