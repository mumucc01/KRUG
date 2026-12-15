import json
from pathlib import Path
from krug.training.checkpoints import place_stage1, FEATURE, PROJECTION
import torch
from safetensors.torch import load_file


def load_backbone(filename):
    """Read a single DiT file or the native Wan safetensors shard index."""
    path = Path(filename).resolve()
    if not path.name.endswith(".index.json"):
        return load_file(str(path), device="cpu")
    index = json.loads(path.read_text())["weight_map"]
    state = {}
    for name in sorted(set(index.values())):
        shard = (path.parent / name).resolve()
        if not shard.is_relative_to(path.parent) or shard.suffix != ".safetensors":
            raise ValueError(f"Invalid shard path {name}")
        tensors = load_file(str(shard), device="cpu")
        if tensors.keys() != {key for key, file in index.items() if file == name}:
            raise ValueError(f"Index does not match {name}")
        state.update(tensors)
    return state


def build_model(args, device):
    if args.stage == 'stage1':
        from krug.models.stage1 import Stage1Model
        task = load_file(args.task_conditioning, device='cpu')
        from krug.models.encoders import InputEncoders
        encoders = InputEncoders(args.vae, args.text_encoder, args.tokenizer)
        model = Stage1Model(task['task_text_features'], encoders=encoders,
                            schedule_shift=args.settings['video_train_schedule_shift'])
        state = load_backbone(args.checkpoint)
        if task[FEATURE].dtype != torch.float32 or task[FEATURE].shape != (5, 4096):
            raise ValueError('Expected five fixed FP32 task vectors of width 4096')
        if FEATURE in state and not torch.equal(state[FEATURE], task[FEATURE]):
            raise ValueError('Task vectors do not match the checkpoint')
        if PROJECTION in task:
            if PROJECTION in state and not torch.equal(task[PROJECTION], state[PROJECTION]):
                raise ValueError('Task projection mismatch')
            state[PROJECTION] = task[PROJECTION]
        (missing, unexpected) = model.dit.load_state_dict(state, strict=False)
        allowed = {'task_text_features', 'task_text_projection.weight'}
        if set(missing) - allowed or unexpected:
            raise ValueError(f'Backbone checkpoint mismatch: {missing}, {unexpected}')
        return place_stage1(model, device)
    from krug.models.video_action import ModelConfig
    config = ModelConfig(
        device=str(device),
        wan_checkpoint_path=args.checkpoint,
        vae_path=args.vae,
        wan_config_path=str(
            Path(__file__).resolve().parents[1] / 'models' / 'backbone'),
        wan_task_text_conditioning_path=args.task_conditioning,
        wan_task_probabilities=args.settings['task_probabilities'],
        wan_frozen=args.stage == 'action_query',
        use_understanding=False,
        num_video_frames=8,
        video_action_freq_ratio=2,
        video_height=352,
        video_width=320,
        batch_size=args.batch_size,
        action_expert_norm_eps=1e-05,
        timestep_sample_method=args.settings['timestep_sample_method'],
        sigmoid_scale=args.settings['sigmoid_scale'],
        min_t=args.settings['min_t'],
        max_t=args.settings['max_t'],
        video_train_schedule_shift=args.settings['video_train_schedule_shift'],
        action_train_schedule_shift=args.settings['action_train_schedule_shift'],
        video_loss_weight=args.settings['video_loss_weight'],
        action_loss_weight=args.settings['action_loss_weight'],
        load_pretrained_backbones=args.stage == 'action_query')
    if args.stage == 'action_query':
        if Path(args.checkpoint).resolve() != Path(args.task_conditioning).resolve():
            raise ValueError('Pass the combined Stage 1 file as both AQT inputs')
        from krug.models.action_query import ActionQueryModel
        return ActionQueryModel(config)
    if args.stage == 'inference':
        from krug.models.video_action import VideoActionModel
        model = VideoActionModel(config)
        model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True), strict=True)
        return model.eval().requires_grad_(False)
    from krug.models.distillation import DistillationModel
    contract = {
        'teacher': {
            'config_path': config.wan_config_path,
            'task_text_conditioning_path': args.task_conditioning,
            'precision': 'bfloat16'},
        'distillation': {
            'alignment_layers': list(range(1, 29)),
            'layer_sampling_mode': 'all',
            'layers_per_step': 28,
            'layer_sampling_seed': args.settings['layer_sampling_seed'],
            'tensorboard_logging_layers': [1, 8, 15, 22, 28],
            'action_query_start': 1,
            'action_query_count': 16,
            'valid_patch_min_fraction': args.settings['valid_patch_min_fraction'],
            'zero_until_step': args.settings['zero_until_step'],
            'warmup_end_step': args.settings['warmup_end_step'],
            'lambda_what_max': args.settings['lambda_what_max']}}
    model = DistillationModel(config, {'distillation': contract})
    if args.checkpoint.endswith('.safetensors'):
        state = load_file(args.checkpoint, device='cpu')
    else:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        state = state.get('module', state.get('model', state))
    for key in (FEATURE, PROJECTION):
        field = 'video_model.wan_model.' + key
        expected = model.state_dict()[field].cpu()
        if not torch.equal(state[field].to(expected.dtype), expected):
            raise ValueError(f'AQT weights and conditioning file disagree on {key}')
    model.load_state_dict(state, strict=True)
    model.synchronize_teacher_from_student()
    return model
