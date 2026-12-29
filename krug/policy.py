"""Load a KRUG RGB policy from its inference weights and configuration."""
import json
import math
from pathlib import Path

import torch

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'model_config.json'


def policy_config(checkpoint, config_path=None):
    if config_path:
        path = Path(config_path)
    else:
        adjacent = Path(checkpoint).with_name('model_config.json')
        path = adjacent if adjacent.is_file() else DEFAULT_CONFIG
    config = json.loads(path.read_text(encoding='utf-8'))
    expected = json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
    for group in ('architecture', 'joint_attention_mode', 'common', 'action_expert'):
        if config[group] != expected[group]:
            raise ValueError(f'Unsupported policy configuration in {path}: {group}')
    if config['model']['wan'] != expected['model']['wan'] or config['model']['use_understanding']:
        raise ValueError('Expected an RGB Wan2.2-TI2V-5B policy')
    config['model'].setdefault('ema', expected['model']['ema'])
    config['training'] = {**expected['training'], **config.get('training', {})}
    options = config['inference']
    for name in ('task_id', 'input_color_order', 'state_input', 'action_target', 'prompt_prefix'):
        options.setdefault(name, expected['inference'][name])
        if name != 'prompt_prefix' and options[name] != expected['inference'][name]:
            raise ValueError(f'Unsupported inference setting: {name}')
    for name in ('video_shift', 'action_shift'):
        if not math.isfinite(options[name]) or options[name] <= 0:
            raise ValueError(f'Invalid {name}')
    steps = options['num_inference_timesteps']
    if type(steps) is not int or steps < 1:
        raise ValueError('Expected a positive number of denoising steps')
    return config


def load_policy(checkpoint, vae, device, settings):
    from krug.models.video_action import ModelConfig, VideoActionModel, install_wan_task_text_conditioning

    geometry, expert = settings['common'], settings['action_expert']
    inference = settings['inference']
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    sampling = settings['training']['task_probabilities'] if 'wan_task_probabilities' in weights else None
    config = ModelConfig(
        device=str(device), vae_path=str(vae), batch_size=1, load_pretrained_backbones=False,
        wan_task_probabilities=sampling,
        wan_config_path=str(Path(__file__).parent / 'models' / 'backbone'),
        video_precision=settings['model']['wan']['precision'],
        joint_attention_mode=settings['joint_attention_mode'],
        action_state_dim=geometry['state_dim'], action_dim=geometry['action_dim'],
        num_video_frames=geometry['num_video_frames'], video_height=geometry['video_height'],
        video_width=geometry['video_width'], video_action_freq_ratio=geometry['video_action_freq_ratio'],
        global_downsample_rate=geometry['global_downsample_rate'],
        action_expert_mode=expert['mode'], action_expert_dim=expert['hidden_size'],
        action_expert_ffn_dim_multiplier=expert['ffn_dim_multiplier'], action_expert_norm_eps=expert['norm_eps'],
        timestep_sample_method='uniform', sigmoid_scale=1., min_t=0., max_t=1.,
        video_train_schedule_shift=inference['video_shift'], action_train_schedule_shift=inference['action_shift'],
        **settings['model']['loss_weights'])
    task = {}
    for key, shape in (('task_text_features', (5, 4096)), ('task_text_projection.weight', (3072, 4096))):
        tensor = weights['video_model.wan_model.' + key]
        if tensor.shape != shape or not tensor.is_floating_point():
            raise ValueError(f'Invalid {key}')
        task[key] = tensor
    model = VideoActionModel(config)
    install_wan_task_text_conditioning(model.video_model.wan_model, task)
    model.video_task_id = model.video_module.task_id = inference['task_id']
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)
