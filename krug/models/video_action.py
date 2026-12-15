import math
import torch
import logging
import torch.nn as nn
from safetensors import safe_open
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from krug.utils.common import get_t_distribution, sample_scheduler_timestep_ids
from krug.wan.modules.model import sinusoidal_embedding_1d
from krug.wan.modules.attention import JOINT_ATTENTION_MODES, build_wan_full_action_causal_mask
from .wan_model import WanVideoModel
from .action_expert import ActionExpert, ActionExpertConfig
from krug.wan.utils.fm import FlowMatchScheduler
logger = logging.getLogger(__name__)
WAN_TASK_TEXT_FEATURES_KEY = 'task_text_features'
WAN_TASK_TEXT_PROJECTION_KEY = 'task_text_projection.weight'


def build_flowmatch_sigma_schedule(num_inference_steps: int, shift: float,
                                   *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if num_inference_steps <= 0:
        raise ValueError(f'num_inference_steps must be positive, got {num_inference_steps}')
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError(f'Flow-matching shift must be finite and positive, got {shift}')
    base_sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=dtype)
    return shift * base_sigmas / (1 + (shift - 1) * base_sigmas)


def load_wan_task_embedding(path: str, expected_dim: int) -> torch.Tensor:
    with safe_open(path, framework='pt', device='cpu') as checkpoint:
        keys = list(checkpoint.keys())
        if keys != ['task_embedding.weight']:
            raise RuntimeError(
                f'Task embedding checkpoint must contain only task_embedding.weight, got {keys}')
        weight = checkpoint.get_tensor('task_embedding.weight')
    if weight.ndim != 2 or int(weight.shape[1]) != int(expected_dim):
        raise RuntimeError(
            f'Task embedding must have shape [num_tasks,{expected_dim}], got {tuple(weight.shape)}')
    if weight.shape[0] < 1 or not torch.isfinite(weight).all().item():
        raise RuntimeError('Task embedding must contain at least one finite row')
    return weight


def install_wan_task_embedding(wan_model: nn.Module, weight: torch.Tensor) -> nn.Embedding:
    task_embedding = nn.Embedding(weight.shape[0], weight.shape[1])
    wan_parameter = next(wan_model.parameters())
    task_embedding.to(device=wan_parameter.device, dtype=weight.dtype)
    with torch.no_grad():
        task_embedding.weight.copy_(weight.to(task_embedding.weight.device))
    wan_model.task_embedding = task_embedding
    return task_embedding


def add_wan_task_embedding(time_embedding: torch.Tensor, task_embedding: nn.Embedding,
                           task_id: int | torch.Tensor) -> torch.Tensor:
    task_ids = normalize_wan_task_ids(
        task_id,
        batch_size=time_embedding.shape[0],
        num_tasks=task_embedding.num_embeddings,
        device=time_embedding.device)
    task_features = task_embedding(task_ids).to(device=time_embedding.device, dtype=time_embedding.dtype)
    if time_embedding.ndim == 3:
        task_features = task_features[:, None, :]
    return time_embedding + task_features


def normalize_wan_task_ids(task_id: int | torch.Tensor, *, batch_size: int,
                           num_tasks: int, device: torch.device) -> torch.Tensor:
    if isinstance(task_id, torch.Tensor):
        task_ids = task_id.to(device=device, dtype=torch.long).flatten()
    else:
        task_ids = torch.tensor([int(task_id)], device=device, dtype=torch.long)
    if task_ids.numel() == 1 and batch_size != 1:
        task_ids = task_ids.expand(batch_size)
    if task_ids.numel() != batch_size:
        raise ValueError(f'WAN task-id batch must contain 1 or {batch_size} values, got {task_ids.numel()}')
    if bool(torch.any((task_ids < 0) | (task_ids >= num_tasks)).item()):
        raise ValueError(f'task_id must be in [0,{num_tasks - 1}], got {task_ids.detach().cpu().tolist()}')
    return task_ids


def load_wan_task_text_conditioning(path: str, *, expected_num_tasks: int = 5, expected_text_dim: int = 4096, expected_model_dim: int=3072, allow_extra_keys: bool=False) -> Dict[str, torch.Tensor]:
    expected_keys = [WAN_TASK_TEXT_FEATURES_KEY, WAN_TASK_TEXT_PROJECTION_KEY]
    with safe_open(path, framework='pt', device='cpu') as checkpoint:
        keys = list(checkpoint.keys())
        if keys != expected_keys if not allow_extra_keys else not set(expected_keys).issubset(keys):
            raise RuntimeError(
                f'Task text-conditioning checkpoint keys invalid (allow_extra_keys={allow_extra_keys}): expected={expected_keys}, got={keys}')
        features = checkpoint.get_tensor(WAN_TASK_TEXT_FEATURES_KEY)
        projection = checkpoint.get_tensor(WAN_TASK_TEXT_PROJECTION_KEY)
    if list(features.shape) != [expected_num_tasks, expected_text_dim]:
        raise RuntimeError(
            f'{WAN_TASK_TEXT_FEATURES_KEY} must have shape [{expected_num_tasks},{expected_text_dim}], got {tuple(features.shape)}')
    if features.dtype != torch.float32:
        raise RuntimeError(f'{WAN_TASK_TEXT_FEATURES_KEY} must be FP32, got {features.dtype}')
    if list(projection.shape) != [expected_model_dim, expected_text_dim]:
        raise RuntimeError(
            f'{WAN_TASK_TEXT_PROJECTION_KEY} must have shape [{expected_model_dim},{expected_text_dim}], got {tuple(projection.shape)}')
    if not torch.isfinite(features).all().item() or not torch.isfinite(projection).all().item():
        raise RuntimeError('Task text-conditioning tensors must be finite')
    return {WAN_TASK_TEXT_FEATURES_KEY: features, WAN_TASK_TEXT_PROJECTION_KEY: projection}


def install_wan_task_text_conditioning(wan_model: nn.Module, state: Dict[str, torch.Tensor]) -> nn.Linear:
    features = state[WAN_TASK_TEXT_FEATURES_KEY]
    projection_weight = state[WAN_TASK_TEXT_PROJECTION_KEY]
    reference_parameter = next(wan_model.parameters())
    wan_model.register_buffer(
        WAN_TASK_TEXT_FEATURES_KEY,
        features.detach().to(
            device=reference_parameter.device,
            dtype=torch.float32),
        persistent=True)
    projection = nn.Linear(
        projection_weight.shape[1],
        projection_weight.shape[0],
        bias=False,
        device=reference_parameter.device,
        dtype=projection_weight.dtype)
    with torch.no_grad():
        projection.weight.copy_(projection_weight.to(device=projection.weight.device))
    wan_model.task_text_projection = projection
    wan_model.num_task_text_features = int(features.shape[0])
    return projection


def add_wan_task_text_conditioning(time_embedding: torch.Tensor, task_text_features: torch.Tensor,
                                   task_text_projection: nn.Linear, task_id: int | torch.Tensor) -> torch.Tensor:
    task_ids = normalize_wan_task_ids(
        task_id,
        batch_size=time_embedding.shape[0],
        num_tasks=task_text_features.shape[0],
        device=time_embedding.device)
    features = task_text_features[task_ids].to(
        device=task_text_projection.weight.device,
        dtype=task_text_projection.weight.dtype)
    task_condition = task_text_projection(features).to(
        device=time_embedding.device, dtype=time_embedding.dtype)
    if time_embedding.ndim == 3:
        task_condition = task_condition[:, None, :]
    return time_embedding + task_condition


@dataclass
class ModelConfig:
    device: str = 'cuda'
    wan_checkpoint_path: str = ''
    vae_path: str = ''
    wan_config_path: str = ''
    video_precision: str = 'bfloat16'
    wan_expected_num_tensors: Optional[int] = None
    wan_task_embedding_path: Optional[str] = None
    wan_task_text_conditioning_path: Optional[str] = None
    wan_task_id: Optional[int] = None
    wan_task_probabilities: Optional[List[float]] = None
    wan_frozen: bool = False
    video_training_strategy: str = 'flow_matching'
    video_rollout_steps: int = 10
    use_understanding: bool = False
    num_layers: int = 30
    action_state_dim: int = 14
    action_dim: int = 14
    action_expert_mode: str = 'compact'
    action_expert_dim: int = 1024
    action_expert_ffn_dim_multiplier: int = 4
    action_expert_ffn_dim: Optional[int] = None
    action_expert_norm_eps: float = 1e-06
    joint_attention_mode: str = 'full_bidirectional'
    global_downsample_rate: int = 3
    video_action_freq_ratio: int = 4
    num_video_frames: int = 4
    timestep_sample_method: str = None
    sigmoid_scale: float = None
    min_t: float = None
    max_t: float = None
    video_train_schedule_shift: float = None
    action_train_schedule_shift: float = None
    video_height: int = 512
    video_width: int = 512
    batch_size: int = None
    training_mode: str = 'finetune'
    video_loss_weight: float = None
    action_loss_weight: float = None
    load_pretrained_backbones: Optional[bool] = None

    def __post_init__(self):
        self.action_expert_norm_eps = float(self.action_expert_norm_eps)
        self.video_loss_weight = float(self.video_loss_weight)
        self.action_loss_weight = float(self.action_loss_weight)
        self.sigmoid_scale = float(self.sigmoid_scale)
        self.min_t = float(self.min_t)
        self.max_t = float(self.max_t)
        self.video_train_schedule_shift = float(self.video_train_schedule_shift)
        self.action_train_schedule_shift = float(self.action_train_schedule_shift)
        self.video_rollout_steps = int(self.video_rollout_steps)
        self.wan_frozen = bool(self.wan_frozen)
        self.joint_attention_mode = str(self.joint_attention_mode)
        if self.joint_attention_mode not in JOINT_ATTENTION_MODES:
            raise ValueError(
                f'joint_attention_mode must be one of {sorted(JOINT_ATTENTION_MODES)}, got {self.joint_attention_mode!r}')
        if self.joint_attention_mode == 'wan_full_action_causal':
            if self.training_mode != 'finetune':
                raise ValueError('wan_full_action_causal requires training_mode=finetune')
        for (name, shift) in (('video_train_schedule_shift', self.video_train_schedule_shift),
                              ('action_train_schedule_shift', self.action_train_schedule_shift)):
            if not math.isfinite(shift) or shift <= 0:
                raise ValueError(f'{name} must be finite and positive, got {shift}')
        if self.video_training_strategy not in {'flow_matching', 'frozen_rollout'}:
            raise ValueError(
                f"video_training_strategy must be 'flow_matching' or 'frozen_rollout', got {self.video_training_strategy!r}")
        if self.video_rollout_steps <= 0:
            raise ValueError('video_rollout_steps must be positive')
        if self.wan_task_embedding_path and self.wan_task_text_conditioning_path:
            raise ValueError('Legacy task embedding and T5 task conditioning are mutually exclusive')
        if self.wan_task_probabilities is not None:
            self.wan_task_probabilities = [float(value) for value in self.wan_task_probabilities]
            if not self.wan_task_probabilities or any(
                    (not math.isfinite(value) or value < 0 for value in self.wan_task_probabilities)):
                raise ValueError('wan_task_probabilities must contain finite non-negative values')
            if sum(self.wan_task_probabilities) <= 0:
                raise ValueError('wan_task_probabilities must have a positive sum')
            if self.wan_task_text_conditioning_path and len(self.wan_task_probabilities) != 5:
                raise ValueError('Five-modal T5 conditioning requires exactly 5 probabilities')
            if self.wan_task_id is not None:
                raise ValueError('Configure either wan_task_id or wan_task_probabilities, not both')
        self.action_chunk_size = self.num_video_frames * self.video_action_freq_ratio


class VideoModule(nn.Module):

    def __init__(self, video_model, dtype, device, grid_sizes, task_id: Optional[int] = None, joint_attention_mode: str = 'full_bidirectional', state_action_len: int =0, register_len: int=0):
        super().__init__()
        self.video_model = video_model
        self.dtype = dtype
        self.device = device
        self.grid_sizes = grid_sizes
        self.task_id = task_id
        self.joint_attention_mode = joint_attention_mode
        self.state_action_len = int(state_action_len)
        self.register_len = int(register_len)
        self._joint_attention_mask_cache = {}

    def get_video_action_attention_mask(self, video_len: int, action_len: int,
                                        *, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.joint_attention_mode == 'full_bidirectional':
            return None
        if self.joint_attention_mode != 'wan_full_action_causal':
            raise RuntimeError(f'Unsupported joint attention mode: {self.joint_attention_mode!r}')
        if action_len != self.state_action_len + self.register_len:
            raise ValueError(
                f'Action token layout differs from causal mask contract: action_len={action_len}, state_action_len={self.state_action_len}, register_len={self.register_len}')
        key = (int(video_len), self.state_action_len, self.register_len, device.type, device.index, dtype)
        mask = self._joint_attention_mask_cache.get(key)
        if mask is None:
            mask = build_wan_full_action_causal_mask(
                int(video_len),
                self.state_action_len,
                self.register_len,
                device=device,
                dtype=dtype)
            self._joint_attention_mask_cache[key] = mask
            logger.info(
                'Joint attention mask initialized: mode=%s backend=sdpa video_tokens=%s state_action_tokens=%s register_tokens=%s shape=%s',
                self.joint_attention_mode,
                video_len,
                self.state_action_len,
                self.register_len,
                tuple(
                    mask.shape))
        return mask

    def prepare_input(self, noisy_video_latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        video_patched = self.video_model.wan_model.patch_embedding(noisy_video_latent)
        video_features = video_patched.flatten(2).transpose(1, 2)
        return video_features

    def preprocess_t5_embeddings(self, language_embeddings) -> torch.Tensor:
        if isinstance(language_embeddings, list):
            text_len = self.video_model.wan_model.text_len
            padded_embeddings = []
            for emb in language_embeddings:
                if emb.shape[0] <= text_len:
                    padded = torch.cat([emb, emb.new_zeros(text_len - emb.shape[0], emb.shape[1])])
                else:
                    padded = emb[:text_len]
                padded_embeddings.append(padded)
            t5_context_raw = torch.stack(padded_embeddings, dim=0)
        else:
            t5_context_raw = language_embeddings
        t5_context = self.video_model.wan_model.text_embedding(t5_context_raw)
        return t5_context

    def get_time_embedding(self, t_video: torch.Tensor, seq_len: int,
                           task_id: Optional[int | torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        if t_video.dim() == 1:
            t_video = t_video.unsqueeze(1).expand(t_video.size(0), seq_len)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            bt = t_video.size(0)
            t_flat = t_video.flatten()
            t_emb = self.video_model.wan_model.time_embedding(
                sinusoidal_embedding_1d(
                    self.video_model.wan_model.freq_dim, t_flat).unflatten(
                    0, (bt, seq_len)).float())
            resolved_task_id = self.task_id if task_id is None else task_id
            if resolved_task_id is not None:
                task_text_features = getattr(self.video_model.wan_model, 'task_text_features', None)
                task_text_projection = getattr(self.video_model.wan_model, 'task_text_projection', None)
                task_embedding = getattr(self.video_model.wan_model, 'task_embedding', None)
                if task_text_features is not None and task_text_projection is not None:
                    t_emb = add_wan_task_text_conditioning(
                        t_emb, task_text_features, task_text_projection, resolved_task_id)
                elif task_embedding is not None:
                    t_emb = add_wan_task_embedding(t_emb, task_embedding, resolved_task_id)
                else:
                    raise RuntimeError('WAN task_id is configured but task conditioning is missing')
            t_emb_proj = self.video_model.wan_model.time_projection(
                t_emb).unflatten(2, (6, self.video_model.wan_model.dim))
            assert t_emb.dtype == torch.float32 and t_emb_proj.dtype == torch.float32
        return (t_emb, t_emb_proj)

    def process_cross_attention(self, video_tokens: torch.Tensor, video_adaln_params: torch.Tensor,
                                layer_idx: int, processed_t5_context: torch.Tensor) -> torch.Tensor:
        wan_layer = self.video_model.wan_model.blocks[layer_idx]
        context_lens = None
        cross_out = wan_layer.cross_attn(wan_layer.norm3(video_tokens), processed_t5_context, context_lens)
        return video_tokens + cross_out

    def compute_adaln_modulation(self, video_adaln_params: torch.Tensor, layer_idx: int) -> tuple:
        wan_layer = self.video_model.wan_model.blocks[layer_idx]
        with torch.amp.autocast('cuda', dtype=torch.float32):
            modulation = (wan_layer.modulation.unsqueeze(0) + video_adaln_params).chunk(6, dim=2)
        return modulation

    def process_ffn(self, video_tokens: torch.Tensor, video_adaln_modulation: tuple,
                    layer_idx: int) -> torch.Tensor:
        wan_layer = self.video_model.wan_model.blocks[layer_idx]
        v_mod = video_adaln_modulation
        ffn_input = wan_layer.norm2(video_tokens).float() * (1 + v_mod[4].squeeze(2)) + v_mod[3].squeeze(2)
        ffn_out = wan_layer.ffn(ffn_input)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            return video_tokens + ffn_out * v_mod[5].squeeze(2)

    def apply_output_head(self, video_tokens: torch.Tensor, video_time_emb: torch.Tensor) -> torch.Tensor:
        x = self.video_model.wan_model.head(video_tokens, video_time_emb)
        x = self.video_model.wan_model.unpatchify(x, self.grid_sizes)
        return torch.stack([u.float() for u in x], dim=0)

    def process_video_action_joint_attention(self, video_tokens: torch.Tensor, action_tokens: torch.Tensor, video_adaln_modulation: tuple,
                                             action_adaln_modulation: tuple, layer_idx: int, action_block: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        wan_layer = self.video_model.wan_model.blocks[layer_idx]
        v_mod = video_adaln_modulation
        a_mod = action_adaln_modulation
        norm_video = wan_layer.norm1(video_tokens).float() * (1 + v_mod[1].squeeze(2)) + v_mod[0].squeeze(2)
        norm_action = action_block.norm1(action_tokens) * (1 + a_mod[1].squeeze(2)) + a_mod[0].squeeze(2)
        (B, L_v, C) = norm_video.shape
        L_a = norm_action.shape[1]
        n = self.video_model.wan_model.num_heads
        d = C // n
        a_qkv = torch.einsum('BTD,KNDE->KBTNE', norm_action, action_block.wan_action_qkv)
        (a_q_h, a_k_h, a_v_h) = (a_qkv[0], a_qkv[1], a_qkv[2])
        a_q = action_block.wan_action_norm_q(a_q_h.flatten(-2)).view(B, L_a, n, d)
        a_k = action_block.wan_action_norm_k(a_k_h.flatten(-2)).view(B, L_a, n, d)
        a_v = a_v_h.view(B, L_a, n, d)
        seq_lens = torch.full((B,), L_v + L_a, dtype=torch.long, device=self.device)
        freqs = self.video_model.wan_model.freqs
        if freqs.device != self.device:
            freqs = freqs.to(self.device)
        attn_mask = self.get_video_action_attention_mask(L_v, L_a, device=a_q.device, dtype=a_q.dtype)
        (y, action_out_h, _) = wan_layer.self_attn(norm_video, seq_lens, self.grid_sizes,
                                                   freqs, action_q=a_q, action_k=a_k, action_v=a_v, attn_mask=attn_mask)
        action_out = action_block.wan_action_o(action_out_h.flatten(2))
        video_tokens = video_tokens + y * v_mod[2].squeeze(2)
        action_tokens = action_tokens + action_out * a_mod[2].squeeze(2)
        return (video_tokens, action_tokens)


class ActionModule(nn.Module):

    def __init__(self, action_expert: ActionExpert, config, video_model, dtype, device):
        super().__init__()
        self.action_expert = action_expert
        self.config = config
        self.video_model = video_model
        self.dtype = dtype
        self.device = device

    def get_time_embedding(self, t: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if t.dim() == 1:
            t = t.unsqueeze(1).expand(t.size(0), seq_len)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            bt = t.size(0)
            t_flat = t.flatten()
            a_e = self.action_expert.time_embedding(
                sinusoidal_embedding_1d(
                    self.action_expert.freq_dim, t_flat).unflatten(
                    0, (bt, seq_len)).float())
            a_e0 = self.action_expert.time_projection(a_e).unflatten(2, (6, self.config.action_expert_dim))
            assert a_e.dtype == torch.float32 and a_e0.dtype == torch.float32
        return (a_e, a_e0)

    def compute_adaln_modulation(self, action_adaln_params: torch.Tensor, layer_idx: int) -> tuple:
        action_layer = self.action_expert.blocks[layer_idx]
        with torch.amp.autocast('cuda', dtype=torch.float32):
            modulation = (action_layer.modulation.unsqueeze(0) + action_adaln_params).chunk(6, dim=2)
        return modulation

    def process_ffn(self, action_tokens: torch.Tensor, action_adaln_modulation: tuple,
                    layer_idx: int) -> torch.Tensor:
        action_block = self.action_expert.blocks[layer_idx]
        a_mod = action_adaln_modulation
        ffn_input = action_block.norm2(action_tokens).float(
        ) * (1 + a_mod[4].squeeze(2)) + a_mod[3].squeeze(2)
        ffn_out = action_block.ffn(ffn_input)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            action_tokens = action_tokens + ffn_out * a_mod[5].squeeze(2)
        return action_tokens


class VideoActionModel(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.dtype = torch.bfloat16
        load_backbones = True if config.load_pretrained_backbones is None else bool(
            config.load_pretrained_backbones)
        self.use_understanding = bool(config.use_understanding)
        logger.info('Joint attention mode: %s', config.joint_attention_mode)
        logger.info('Initializing WAN video model...')
        if load_backbones:
            self.video_model = WanVideoModel.from_pretrained(
                checkpoint_path=config.wan_checkpoint_path,
                vae_path=config.vae_path,
                config_path=config.wan_config_path,
                device=config.device,
                precision=config.video_precision,
                expected_num_tensors=config.wan_expected_num_tensors)
        else:
            self.video_model = WanVideoModel.from_config(
                config_path=config.wan_config_path,
                vae_path=config.vae_path,
                device=config.device,
                precision=config.video_precision)
        self.video_task_id = None
        self.wan_task_embedding_load_report = None
        self.wan_task_text_conditioning_load_report = None
        wan_dim = getattr(self.video_model.wan_model.config, 'dim', 3072)
        wan_text_dim = getattr(self.video_model.wan_model, 'text_dim', 4096)
        if config.wan_task_text_conditioning_path:
            task_state = load_wan_task_text_conditioning(
                config.wan_task_text_conditioning_path,
                expected_num_tasks=5,
                expected_text_dim=wan_text_dim,
                expected_model_dim=wan_dim)
            projection = install_wan_task_text_conditioning(self.video_model.wan_model, task_state)
            if config.wan_task_id is not None:
                task_id = int(config.wan_task_id)
                if task_id < 0 or task_id >= task_state[WAN_TASK_TEXT_FEATURES_KEY].shape[0]:
                    raise ValueError(f'WAN task_id must be in [0,4], got {task_id}')
                self.video_task_id = task_id
            probabilities = config.wan_task_probabilities
            if probabilities is not None and len(probabilities) != 5:
                raise ValueError(
                    f'Five-modal WAN requires exactly 5 task probabilities, got {len(probabilities)}')
            self.wan_task_text_conditioning_load_report = {
                'path': str(
                    config.wan_task_text_conditioning_path),
                'loaded_tensor_count': 2,
                'features_shape': list(
                    task_state[WAN_TASK_TEXT_FEATURES_KEY].shape),
                'features_dtype': str(
                    task_state[WAN_TASK_TEXT_FEATURES_KEY].dtype),
                'projection_shape': list(
                    task_state[WAN_TASK_TEXT_PROJECTION_KEY].shape),
                'projection_dtype': str(
                    task_state[WAN_TASK_TEXT_PROJECTION_KEY].dtype),
                'task_id': self.video_task_id,
                'task_probabilities': probabilities,
                'trainable': bool(
                    projection.weight.requires_grad)}
            logger.info('Loaded WAN five-modal T5 task conditioning: %s',
                        self.wan_task_text_conditioning_load_report)
        elif config.wan_task_embedding_path:
            task_weight = load_wan_task_embedding(config.wan_task_embedding_path, expected_dim=wan_dim)
            task_id = 0 if config.wan_task_id is None else int(config.wan_task_id)
            if task_id < 0 or task_id >= task_weight.shape[0]:
                raise ValueError(f'WAN task_id must be in [0,{task_weight.shape[0] - 1}], got {task_id}')
            task_embedding = install_wan_task_embedding(self.video_model.wan_model, task_weight)
            self.video_task_id = task_id
            self.wan_task_embedding_load_report = {
                'path': str(
                    config.wan_task_embedding_path), 'shape': list(
                    task_weight.shape), 'dtype': str(
                    task_weight.dtype), 'task_id': task_id, 'trainable': bool(
                    task_embedding.weight.requires_grad)}
            logger.info('Loaded WAN RGB task conditioning: %s', self.wan_task_embedding_load_report)
        elif config.wan_task_id is not None:
            raise ValueError('wan_task_id requires a WAN task-conditioning path')
        if config.wan_task_probabilities is not None:
            probabilities = torch.tensor(config.wan_task_probabilities, dtype=torch.float64)
            probabilities = probabilities / probabilities.sum()
            self.register_buffer('wan_task_probabilities', probabilities, persistent=True)
        else:
            self.wan_task_probabilities = None
        self.wan_frozen = bool(config.wan_frozen)
        if self.wan_frozen:
            for parameter in self.video_model.wan_model.parameters():
                parameter.requires_grad = False
            self.video_model.wan_model.eval()
            logger.info('WAN frozen before optimizer construction: parameters=%s trainable=0', sum(
                (parameter.numel() for parameter in self.video_model.wan_model.parameters())))
        wan_num_heads = getattr(self.video_model.wan_model.config, 'num_heads', 24)
        wan_ffn_dim = getattr(self.video_model.wan_model.config, 'ffn_dim', None)
        wan_head_dim = wan_dim // wan_num_heads
        logger.info('Model configurations:')
        logger.info(f'  WAN: {wan_num_heads} heads × {wan_head_dim} head_dim = {wan_dim}D')
        wan_config = {
            'dim': wan_dim,
            'ffn_dim': wan_ffn_dim,
            'num_heads': wan_num_heads,
            'head_dim': wan_head_dim}
        logger.info('Initializing Action Expert...')
        if config.training_mode == 'pretrain':
            action_chunk_size_for_expert = config.action_chunk_size
        else:
            action_chunk_size_for_expert = config.action_chunk_size + 1
        num_registers = 0 if config.training_mode == 'pretrain' else 4
        action_ffn_dim = int(
            config.action_expert_ffn_dim) if config.action_expert_ffn_dim is not None else int(
            config.action_expert_dim *
            config.action_expert_ffn_dim_multiplier)
        if config.action_expert_mode not in {'compact', 'wan_fullwidth'}:
            raise ValueError(f'Unsupported action_expert_mode: {config.action_expert_mode!r}')
        if config.action_expert_mode == 'wan_fullwidth':
            if config.action_expert_dim != wan_dim:
                raise ValueError(
                    f'wan_fullwidth requires action hidden size to equal WAN: action={config.action_expert_dim}, wan={wan_dim}')
            if wan_ffn_dim is None or action_ffn_dim != int(wan_ffn_dim):
                raise ValueError(
                    f'wan_fullwidth requires action FFN size to equal WAN: action={action_ffn_dim}, wan={wan_ffn_dim}')
        action_config = ActionExpertConfig(
            architecture_mode=config.action_expert_mode,
            dim=config.action_expert_dim,
            ffn_dim=action_ffn_dim,
            num_layers=config.num_layers,
            state_dim=config.action_state_dim,
            action_dim=config.action_dim,
            chunk_size=action_chunk_size_for_expert,
            num_registers=num_registers,
            video_feature_dim=wan_dim,
            causal=False,
            eps=config.action_expert_norm_eps,
            training_mode=config.training_mode)
        self.action_expert = ActionExpert(action_config, wan_config)
        self.device = next(self.video_model.parameters()).device
        self.action_expert.to(device=self.device, dtype=self.dtype)
        self.vlm_model = None
        logger.info('Understanding branch: disabled')
        self.action_expert.time_embedding.to(dtype=torch.float32)
        self.action_expert.time_projection.to(dtype=torch.float32)
        lat_T = 1 + config.num_video_frames // 4
        lat_H = config.video_height // 32
        lat_W = config.video_width // 32
        batch_size = config.batch_size
        self.grid_sizes = torch.tensor([lat_T, lat_H, lat_W], dtype=torch.long,
                                       device=self.device).unsqueeze(0).expand(batch_size, -1)
        logger.info(f'Pre-computed grid_sizes: T={lat_T}, H={lat_H}, W={lat_W}')
        self.video_module = VideoModule(
            self.video_model,
            self.dtype,
            self.device,
            self.grid_sizes,
            task_id=self.video_task_id,
            joint_attention_mode=config.joint_attention_mode,
            state_action_len=action_chunk_size_for_expert,
            register_len=num_registers)
        self.action_module = ActionModule(
            self.action_expert,
            self.config,
            self.video_model,
            self.dtype,
            self.device)
        self.training_t_distribution = get_t_distribution(config)
        logger.info(
            'Training timestep distribution: method=%s scale=%s range=[%s, %s]',
            config.timestep_sample_method,
            config.sigmoid_scale,
            config.min_t,
            config.max_t)
        try:
            self.fm_train_scheduler = FlowMatchScheduler(
                shift=config.video_train_schedule_shift,
                sigma_min=0.0,
                extra_one_step=True,
                num_train_timesteps=1000)
            self.fm_train_scheduler.set_timesteps(num_inference_steps=1000, training=True)
            logger.info(
                'Initialized FlowMatchScheduler for training (video): shift=%s',
                config.video_train_schedule_shift)
        except Exception as e:
            logger.warning(f'Failed to init FlowMatchScheduler: {e}')
        try:
            self.fm_train_scheduler_action = FlowMatchScheduler(
                shift=config.action_train_schedule_shift,
                sigma_min=0.0,
                extra_one_step=True,
                num_train_timesteps=1000)
            self.fm_train_scheduler_action.set_timesteps(num_inference_steps=1000, training=True)
            logger.info(
                'Initialized FlowMatchScheduler for training (action): shift=%s',
                config.action_train_schedule_shift)
        except Exception as e:
            logger.warning(f'Failed to init FlowMatchScheduler for action: {e}')
        self.log_parameter_counts()

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, 'wan_frozen', False):
            self.video_model.wan_model.eval()
        return self

    def sample_video_task_ids(self, batch_size: int) -> torch.Tensor:
        if self.wan_task_probabilities is None:
            if self.video_task_id is None:
                raise RuntimeError('No WAN task probabilities or fixed task_id are configured')
            return torch.full((batch_size,), int(self.video_task_id), device=self.device, dtype=torch.long)
        return torch.multinomial(self.wan_task_probabilities.to(device=self.device),
                                 num_samples=batch_size, replacement=True).to(dtype=torch.long)

    def log_parameter_counts(self):
        total_params = sum((p.numel() for p in self.parameters()))
        trainable_params = sum((p.numel() for p in self.parameters() if p.requires_grad))
        video_params = sum((p.numel() for p in self.video_model.parameters()))
        action_params = sum((p.numel() for p in self.action_expert.parameters()))
        logger.info('VideoActionModel parameter breakdown:')
        logger.info(f'  Total parameters: {total_params / 1000000000.0:.2f}B')
        logger.info(f'  Trainable parameters: {trainable_params / 1000000000.0:.2f}B')
        logger.info(f'  Video Model (WAN): {video_params / 1000000000.0:.2f}B')
        logger.info(f'  Action Expert: {action_params / 1000000.0:.1f}M')
        logger.info('  VLM (frozen): disabled')
        logger.info('  Und Expert: disabled')

    def forward(self, first_frame: torch.Tensor, video_frames: Optional[torch.Tensor] = None, state: torch.Tensor = None, actions: torch.Tensor =None, language_embeddings: Optional[List[torch.Tensor]]=None, vlm_inputs: Optional[List]=None, return_dict: bool=True, video_latent: Optional[torch.Tensor]=None, condition_video_latent: Optional[torch.Tensor]=None, processed_t5_context: Optional[torch.Tensor]=None, video_timestep: Optional[torch.Tensor]=None, video_dt: Optional[torch.Tensor]=None, video_task_ids: Optional[torch.Tensor]=None) -> Dict[str, torch.Tensor]:
        if video_frames is None:
            raise ValueError('flow_matching training requires video_frames')
        return self.training_step(first_frame=first_frame, video_frames=video_frames, state=state, actions=actions,
                                  language_embeddings=language_embeddings, vlm_inputs=vlm_inputs, video_task_ids=video_task_ids, return_dict=return_dict)

    def _joint_video_action_velocity(self, *, video_latent: torch.Tensor, noisy_actions: torch.Tensor,
                                     state: Optional[torch.Tensor], processed_t5_context: torch.Tensor, video_timestep: torch.Tensor, action_timestep: torch.Tensor, video_task_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(video_latent.shape[0])
        video_tokens = self.video_module.prepare_input(video_latent.to(self.dtype))
        if self.action_expert.config.num_registers > 0 and self.action_expert.registers is not None:
            registers = self.action_expert.registers.expand(batch_size, -1, -1)
        else:
            registers = None
        if self.config.training_mode == 'pretrain':
            action_tokens = self.action_expert.input_encoder(None, noisy_actions, registers)
        else:
            if state is None:
                raise ValueError('state is required for finetune V-A rollout')
            action_tokens = self.action_expert.input_encoder(
                state.unsqueeze(1).to(self.dtype), noisy_actions, registers)
        (video_head_time_emb, video_adaln_params) = self.video_module.get_time_embedding(
            video_timestep, video_tokens.shape[1], task_id=video_task_ids)
        (action_head_time_emb, action_adaln_params) = self.action_module.get_time_embedding(
            action_timestep, action_tokens.shape[1])
        with torch.autocast(device_type='cuda', dtype=self.video_model.precision):
            for layer_idx in range(self.config.num_layers):
                video_adaln_modulation = self.video_module.compute_adaln_modulation(
                    video_adaln_params, layer_idx)
                action_adaln_modulation = self.action_module.compute_adaln_modulation(
                    action_adaln_params, layer_idx)
                (video_tokens,
                 action_tokens) = self.video_module.process_video_action_joint_attention(video_tokens,
                                                                                         action_tokens,
                                                                                         video_adaln_modulation,
                                                                                         action_adaln_modulation,
                                                                                         layer_idx,
                                                                                         self.action_expert.blocks[layer_idx])
                video_tokens = self.video_module.process_cross_attention(
                    video_tokens, video_adaln_params, layer_idx, processed_t5_context)
                video_tokens = self.video_module.process_ffn(video_tokens, video_adaln_modulation, layer_idx)
                action_tokens = self.action_module.process_ffn(
                    action_tokens, action_adaln_modulation, layer_idx)
            video_velocity = self.video_module.apply_output_head(video_tokens, video_head_time_emb)
            action_velocity_full = self.action_expert.decoder(action_tokens, action_head_time_emb)
            usable_length = action_velocity_full.shape[1] - self.action_expert.config.num_registers
            if self.config.training_mode == 'pretrain':
                action_velocity = action_velocity_full[:, :usable_length, :]
            else:
                action_velocity = action_velocity_full[:, 1:usable_length, :]
        return (video_velocity, action_velocity)

    def training_step(self, first_frame: torch.Tensor, video_frames: torch.Tensor, state: torch.Tensor = None, actions: torch.Tensor = None, language_embeddings: Optional[List[torch.Tensor]] =None, vlm_inputs: Optional[List]=None, video_task_ids: Optional[torch.Tensor]=None, return_dict: bool=True) -> Dict[str, torch.Tensor]:
        B = video_frames.shape[0]
        task_text_features = getattr(self.video_model.wan_model, WAN_TASK_TEXT_FEATURES_KEY, None)
        task_embedding = getattr(self.video_model.wan_model, 'task_embedding', None)
        num_tasks = int(task_text_features.shape[0]) if task_text_features is not None else int(
            task_embedding.num_embeddings) if task_embedding is not None else 0
        if num_tasks:
            if video_task_ids is None:
                if self.video_task_id is None:
                    raise ValueError(
                        'Flow-matching with sampled task conditioning requires Dataset video_task_ids; model-side sampling would decouple task_id from the supervised modality')
                video_task_ids = torch.full((B,), int(self.video_task_id),
                                            device=self.device, dtype=torch.long)
            else:
                video_task_ids = normalize_wan_task_ids(
                    video_task_ids, batch_size=B, num_tasks=num_tasks, device=self.device)
        elif video_task_ids is not None:
            raise ValueError('Dataset supplied video_task_ids but WAN task conditioning is disabled')
        first_frame_norm = (first_frame * 2.0 - 1.0).unsqueeze(2)
        video_normalized = (video_frames * 2.0 - 1.0).permute(0, 2, 1, 3, 4)
        full_video = torch.cat([first_frame_norm, video_normalized], dim=2)
        with torch.no_grad():
            clean_full_latent = self.video_model.encode_video(full_video.to(self.dtype))
            condition_frame_latent = self.video_model.encode_video(first_frame_norm.to(self.dtype))
        timestep_id = sample_scheduler_timestep_ids(self.fm_train_scheduler, self.training_t_distribution, B)
        video_t_embed = self.fm_train_scheduler.timesteps[timestep_id].to(
            dtype=self.dtype, device=self.device)
        sigma = self.fm_train_scheduler.sigmas[timestep_id].to(
            dtype=self.dtype, device=self.device).view(B, 1, 1, 1, 1)
        video_noise = torch.randn_like(clean_full_latent, dtype=self.dtype)
        noisy_video_latent = clean_full_latent * (1 - sigma) + video_noise * sigma
        noisy_video_latent[:, :, 0:1] = condition_frame_latent
        video_target = video_noise - clean_full_latent
        video_target[:, :, 0:1] = 0
        video_tokens = self.video_module.prepare_input(noisy_video_latent.to(self.dtype))
        timestep_id_action = sample_scheduler_timestep_ids(
            self.fm_train_scheduler_action, self.training_t_distribution, B)
        action_t_embed = self.fm_train_scheduler_action.timesteps[timestep_id_action].to(
            dtype=self.dtype, device=self.device)
        sigma_action = self.fm_train_scheduler_action.sigmas[timestep_id_action].to(
            dtype=self.dtype, device=self.device).view(B, 1, 1)
        action_noise = torch.randn_like(actions, dtype=self.dtype)
        noisy_actions = actions * (1 - sigma_action) + action_noise * sigma_action
        action_target = action_noise - actions
        if self.action_expert.config.num_registers > 0 and self.action_expert.registers is not None:
            registers = self.action_expert.registers.expand(B, -1, -1)
        else:
            registers = None
        if self.config.training_mode == 'pretrain':
            action_tokens = self.action_expert.input_encoder(None, noisy_actions, registers)
        else:
            state_tokens = state.unsqueeze(1).to(self.dtype)
            action_tokens = self.action_expert.input_encoder(state_tokens, noisy_actions, registers)
        (video_head_time_emb, video_adaln_params) = self.video_module.get_time_embedding(
            video_t_embed, video_tokens.shape[1], task_id=video_task_ids)
        (action_head_time_emb, action_adaln_params) = self.action_module.get_time_embedding(
            action_t_embed, action_tokens.shape[1])
        processed_t5_context = self.video_module.preprocess_t5_embeddings(language_embeddings)
        with torch.autocast(device_type='cuda', dtype=self.video_model.precision):
            for layer_idx in range(self.config.num_layers):
                video_adaln_modulation = self.video_module.compute_adaln_modulation(
                    video_adaln_params, layer_idx)
                action_adaln_modulation = self.action_module.compute_adaln_modulation(
                    action_adaln_params, layer_idx)
                (video_tokens,
                 action_tokens) = self.video_module.process_video_action_joint_attention(video_tokens,
                                                                                         action_tokens,
                                                                                         video_adaln_modulation,
                                                                                         action_adaln_modulation,
                                                                                         layer_idx,
                                                                                         self.action_expert.blocks[layer_idx])
                video_tokens = self.video_module.process_cross_attention(
                    video_tokens, video_adaln_params, layer_idx, processed_t5_context)
                video_tokens = self.video_module.process_ffn(video_tokens, video_adaln_modulation, layer_idx)
                action_tokens = self.action_module.process_ffn(
                    action_tokens, action_adaln_modulation, layer_idx)
            video_pred = self.video_module.apply_output_head(video_tokens, video_head_time_emb)
            action_pred_full = self.action_expert.decoder(action_tokens, action_head_time_emb)
            up_len = action_pred_full.shape[1] - self.action_expert.config.num_registers
            if self.config.training_mode == 'pretrain':
                action_pred = action_pred_full[:, :up_len, :]
            else:
                action_pred = action_pred_full[:, 1:up_len, :]
            video_pred_masked = video_pred.clone()
            video_pred_masked[:, :, 0:1] = 0
            video_loss = torch.nn.functional.mse_loss(video_pred_masked, video_target, reduction='mean')
            action_loss = torch.nn.functional.mse_loss(action_pred, action_target, reduction='mean')
        total_loss = self.config.video_loss_weight * video_loss + self.config.action_loss_weight * action_loss
        if return_dict:
            result = {
                'total_loss': total_loss,
                'video_loss': video_loss,
                'action_loss': action_loss,
                'video_timestep_mean': sigma.float().mean().item(),
                'action_timestep_mean': sigma_action.float().mean().item()}
            if video_task_ids is not None:
                task_counts = torch.bincount(video_task_ids, minlength=num_tasks)
                for (task_id, count) in enumerate(task_counts):
                    result[f'video_task_{task_id}_count'] = count.detach().float()
            return result

    def inference_step(self, first_frame: torch.Tensor, state: torch.Tensor = None, num_inference_steps: int = 50, language_embeddings: Optional[List[torch.Tensor]] =None, vlm_inputs: Optional[List]=None, video_task_ids: Optional[torch.Tensor]=None, video_schedule_shift: float=1.0, action_schedule_shift: float=1.0, decode_video: bool=True) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        B = first_frame.shape[0]
        language_embeddings = [emb.to(self.device).to(self.dtype) for emb in language_embeddings]
        if self.config.training_mode != 'pretrain':
            if state is None:
                raise ValueError('state is required for finetune inference mode')
            state = state.to(self.device).to(self.dtype)
        first_frame = first_frame.to(self.device).to(self.dtype)
        if video_task_ids is not None:
            num_tasks = int(
                getattr(
                    self.video_model.wan_model,
                    'num_task_text_features',
                    getattr(
                        getattr(
                            self.video_model.wan_model,
                            'task_embedding',
                            None),
                        'num_embeddings',
                        0)))
            video_task_ids = normalize_wan_task_ids(
                video_task_ids, batch_size=B, num_tasks=num_tasks, device=self.device)
        elif hasattr(self.video_model.wan_model, WAN_TASK_TEXT_FEATURES_KEY):
            video_task_ids = self.sample_video_task_ids(B)
        first_frame_norm = (first_frame * 2.0 - 1.0).unsqueeze(2)
        with torch.no_grad():
            condition_frame_latent = self.video_model.encode_video(first_frame_norm.to(self.dtype))
        (B, C_latent, f_latent, H_latent, W_latent) = condition_frame_latent.shape
        num_total_latent_frames = 1 + self.config.num_video_frames // 4
        video_latent = torch.randn((B, C_latent, num_total_latent_frames, H_latent,
                                   W_latent), device=self.device, dtype=self.dtype)
        video_latent[:, :, 0:1] = condition_frame_latent
        action_shape = (B, self.config.action_chunk_size, self.config.action_dim)
        action_latent = torch.randn(action_shape, device=self.device, dtype=self.dtype)
        processed_t5_context = self.video_module.preprocess_t5_embeddings(language_embeddings)
        video_sigmas = build_flowmatch_sigma_schedule(
            num_inference_steps,
            video_schedule_shift,
            device=self.device,
            dtype=self.dtype)
        action_sigmas = build_flowmatch_sigma_schedule(
            num_inference_steps,
            action_schedule_shift,
            device=self.device,
            dtype=self.dtype)
        for i in range(num_inference_steps):
            video_t = video_sigmas[i]
            action_t = action_sigmas[i]
            video_dt = video_sigmas[i + 1] - video_t
            action_dt = action_sigmas[i + 1] - action_t
            video_t_scaled = (video_t * 1000).expand(B).to(self.dtype)
            action_t_scaled = (action_t * 1000).expand(B).to(self.dtype)
            (video_velocity,
             action_velocity) = self._joint_video_action_velocity(video_latent=video_latent,
                                                                  noisy_actions=action_latent,
                                                                  state=state,
                                                                  processed_t5_context=processed_t5_context,
                                                                  video_timestep=video_t_scaled,
                                                                  action_timestep=action_t_scaled,
                                                                  video_task_ids=video_task_ids)
            video_latent = video_latent + video_velocity * video_dt
            action_latent = action_latent + action_velocity * action_dt
            video_latent[:, :, 0:1] = condition_frame_latent
            continue
        predicted_frames = None
        if decode_video:
            with torch.no_grad():
                decoded_frames = self.video_model.decode_video(video_latent)
                predicted_frames = decoded_frames[:, :, 1:]
                predicted_frames = (predicted_frames + 1.0) / 2.0
                predicted_frames = torch.clamp(predicted_frames, 0, 1).float()
        predicted_actions = action_latent.float()
        return (predicted_frames, predicted_actions)
