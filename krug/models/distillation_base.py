from __future__ import annotations
import logging
from typing import Any, Mapping
import torch
import torch.nn as nn
import torch.nn.functional as F
from krug.wan.modules.attention import flash_attention
from krug.wan.modules.model import rope_apply, sinusoidal_embedding_1d
from krug.utils.timestep_contract import ASYMMETRIC_TIMESTEP_MODE
from krug.utils.distillation_contract import select_alignment_layers, what_loss_weight
from krug.utils.readout import parameter_free_video_readout
from .video_action import VideoActionModel, ModelConfig, WAN_TASK_TEXT_FEATURES_KEY, add_wan_task_text_conditioning
LOGGER = logging.getLogger(__name__)


def _value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


class FrozenTeacherPrefix(nn.Module):

    def _time_embedding(self, token_timestep: torch.Tensor, seq_len: int,
                        task_ids: torch.Tensor) -> torch.Tensor:
        if token_timestep.ndim != 2 or token_timestep.shape[1] != seq_len:
            raise ValueError(
                f'Teacher token timestep must be [B,video_seq_len]; got {tuple(token_timestep.shape)} for seq_len={seq_len}')
        with torch.amp.autocast('cuda', dtype=torch.float32):
            batch_size = token_timestep.shape[0]
            embedding = self.wan.time_embedding(
                sinusoidal_embedding_1d(
                    self.wan.freq_dim, token_timestep.flatten()).unflatten(
                    0, (batch_size, seq_len)).float())
            embedding = add_wan_task_text_conditioning(
                embedding,
                getattr(
                    self.wan,
                    WAN_TASK_TEXT_FEATURES_KEY),
                self.wan.task_text_projection,
                task_ids)
            projected = self.wan.time_projection(embedding).unflatten(2, (6, self.wan.dim))
        if projected.dtype != torch.float32:
            raise RuntimeError('Teacher AdaLN time projection must be FP32')
        return projected

    def forward_readouts(self, noisy_video_latent: torch.Tensor, token_timestep: torch.Tensor, language_embeddings: torch.Tensor, task_ids: torch.Tensor,
                         action_queries: dict[int, torch.Tensor], selected_layers: tuple[int, ...], grid_sizes: torch.Tensor, future_valid_mask: torch.Tensor) -> dict[int, torch.Tensor]:
        if not selected_layers:
            raise ValueError('At least one Teacher alignment layer is required')
        stop_layer = max(selected_layers)
        if stop_layer > self.max_alignment_layer:
            raise ValueError('Selected Teacher layer exceeds the instantiated prefix')
        batch_size = noisy_video_latent.shape[0]
        tokens = self.wan.patch_embedding(noisy_video_latent).flatten(2).transpose(1, 2)
        seq_len = tokens.shape[1]
        expected_tokens = int(grid_sizes[0].prod().item())
        if seq_len != expected_tokens:
            raise ValueError(f'Teacher token count {seq_len} != grid product {expected_tokens}')
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=tokens.device)
        if self.wan.freqs.device != tokens.device:
            self.wan.freqs = self.wan.freqs.to(tokens.device)
        adaln = self._time_embedding(token_timestep, seq_len, task_ids)
        context = self.wan.text_embedding(language_embeddings)
        condition_token_count = int(grid_sizes[0, 1].item() * grid_sizes[0, 2].item())
        selected = set(selected_layers)
        outputs: dict[int, torch.Tensor] = {}
        with torch.autocast(device_type='cuda', dtype=self.precision):
            for (layer_idx, block) in enumerate(self.wan.blocks):
                if layer_idx > stop_layer:
                    break
                with torch.amp.autocast('cuda', dtype=torch.float32):
                    modulation = (block.modulation.unsqueeze(0) + adaln).chunk(6, dim=2)
                norm_video = block.norm1(tokens).float() * \
                    (1 + modulation[1].squeeze(2)) + modulation[0].squeeze(2)
                heads = block.self_attn.num_heads
                head_dim = block.self_attn.head_dim
                query = block.self_attn.norm_q(
                    block.self_attn.q(norm_video)).view(
                    batch_size, seq_len, heads, head_dim)
                key = block.self_attn.norm_k(
                    block.self_attn.k(norm_video)).view(
                    batch_size, seq_len, heads, head_dim)
                value = block.self_attn.v(norm_video).view(batch_size, seq_len, heads, head_dim)
                key_rope = rope_apply(key, grid_sizes, self.wan.freqs)
                if layer_idx in selected:
                    outputs[layer_idx] = parameter_free_video_readout(
                        action_queries[layer_idx],
                        key_rope,
                        value,
                        future_valid_mask=future_valid_mask,
                        condition_token_count=condition_token_count)
                if layer_idx == stop_layer:
                    break
                query_rope = rope_apply(query, grid_sizes, self.wan.freqs)
                attended = flash_attention(
                    q=query_rope,
                    k=key_rope,
                    v=value,
                    k_lens=seq_lens,
                    window_size=block.self_attn.window_size)
                attended = block.self_attn.o(attended.flatten(2))
                with torch.amp.autocast('cuda', dtype=torch.float32):
                    tokens = tokens + attended * modulation[2].squeeze(2)
                tokens = tokens + block.cross_attn(block.norm3(tokens), context, None)
                ffn_out = block.ffn(block.norm2(tokens).float() *
                                    (1 + modulation[4].squeeze(2)) + modulation[3].squeeze(2))
                with torch.amp.autocast('cuda', dtype=torch.float32):
                    tokens = tokens + ffn_out * modulation[5].squeeze(2)
        if set(outputs) != selected:
            raise RuntimeError(f'Teacher produced layers {sorted(outputs)}, expected {sorted(selected)}')
        return outputs


class DistillationBase(VideoActionModel):

    def __init__(self, config: ModelConfig, runtime_config: Any) -> None:
        if config.wan_task_embedding_path or config.wan_task_text_conditioning_path:
            raise ValueError('distillation_base Student must not have task embedding/conditioning')
        if config.wan_task_id is not None or config.wan_task_probabilities is not None:
            raise ValueError('distillation_base Student must not receive task IDs/probabilities')
        if config.video_training_strategy != 'flow_matching':
            raise ValueError('distillation_base requires flow_matching Student training')
        if config.joint_attention_mode != 'full_bidirectional':
            raise ValueError('distillation_base readout currently requires full_bidirectional attention')
        super().__init__(config)
        stage_config = _value(runtime_config, 'distillation_base')
        if stage_config is None:
            raise ValueError('Missing top-level distillation_base configuration')
        timestep_conditioning = _value(stage_config, 'timestep_conditioning')
        timestep_mode = str(_value(timestep_conditioning, 'mode', ''))
        if timestep_mode != ASYMMETRIC_TIMESTEP_MODE:
            raise ValueError(
                f'asymmetric-timestep entry requires distillation_base.timestep_conditioning.mode={ASYMMETRIC_TIMESTEP_MODE}')
        distill = _value(stage_config, 'distillation')
        teacher_config = _value(stage_config, 'teacher')
        layers = tuple((int(value) for value in _value(distill, 'alignment_layers', [])))
        if not layers or tuple(sorted(set(layers))) != layers:
            raise ValueError('alignment_layers must be a non-empty sorted unique list')
        if layers[0] < 0 or layers[-1] >= config.num_layers:
            raise ValueError('alignment_layers fall outside the Student WAN')
        self.alignment_layers = layers
        self.layer_sampling_mode = str(_value(distill, 'layer_sampling_mode', 'all'))
        self.layers_per_step = int(_value(distill, 'layers_per_step', len(layers)))
        self.layer_sampling_seed = int(_required(distill, 'layer_sampling_seed'))
        self.lambda_what_max = float(_required(distill, 'lambda_what_max'))
        self.what_zero_until_step = int(_required(distill, 'zero_until_step'))
        self.what_warmup_end_step = int(_required(distill, 'warmup_end_step'))
        self.valid_patch_min_fraction = float(_required(distill, 'valid_patch_min_fraction'))
        if not 0 < self.valid_patch_min_fraction <= 1:
            raise ValueError('valid_patch_min_fraction must be in (0,1]')
        self.action_query_start = int(_value(distill, 'action_query_start', 1))
        self.action_query_count = int(_value(distill, 'action_query_count', config.action_chunk_size))
        if self.action_query_start != 1 or self.action_query_count != config.action_chunk_size:
            raise ValueError('distillation_base requires the 16 action queries after the state token')
        what_loss_weight(
            0,
            zero_until_step=self.what_zero_until_step,
            warmup_end_step=self.what_warmup_end_step,
            maximum=self.lambda_what_max)
        select_alignment_layers(
            self.alignment_layers,
            mode=self.layer_sampling_mode,
            layers_per_step=self.layers_per_step,
            seed=self.layer_sampling_seed,
            step=0)
        self._distillation_step = 0
        teacher = FrozenTeacherPrefix(
            teacher_config, max_alignment_layer=max(
                self.alignment_layers), device=self.device)
        object.__setattr__(self, '_frozen_teacher_prefix', teacher)
        if any((name.startswith('_frozen_teacher_prefix') for (name, _) in self.named_parameters())):
            raise RuntimeError('Frozen Teacher was accidentally registered in Student parameters')
        LOGGER.info(
            'distillation_base initialized: Student RGB WAN=%s Action=random layers=%s sampling=%s lambda_what_max=%s schedule=%s..%s Teacher=headless-prefix timestep_mode=%s',
            config.wan_checkpoint_path,
            self.alignment_layers,
            self.layer_sampling_mode,
            self.lambda_what_max,
            self.what_zero_until_step,
            self.what_warmup_end_step,
            timestep_mode)

    @property
    def frozen_teacher_prefix(self) -> FrozenTeacherPrefix:
        return object.__getattribute__(self, '_frozen_teacher_prefix')

    def set_distillation_step(self, step: int) -> None:
        self._distillation_step = int(step)

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self, '_frozen_teacher_prefix'):
            self.frozen_teacher_prefix.eval()
        return self

    def _future_valid_mask(self, pixel_mask: torch.Tensor, grid_sizes: torch.Tensor) -> torch.Tensor:
        if pixel_mask.ndim != 3:
            raise ValueError('video_valid_pixel_mask must be [B,H,W]')
        (grid_t, grid_h, grid_w) = [int(value) for value in grid_sizes[0].tolist()]
        if not bool((grid_sizes == grid_sizes[:1]).all().item()):
            raise ValueError('distillation_base requires one shared latent grid within a batch')
        patch_fraction = F.adaptive_avg_pool2d(pixel_mask[:, None].float(), (grid_h, grid_w))[:, 0]
        spatial_valid = patch_fraction >= self.valid_patch_min_fraction
        return spatial_valid.flatten(1).repeat(1, grid_t - 1)


def _required(config, name):
    value = _value(config, name)
    if value is None:
        raise ValueError(f'Supply training setting: {name}')
    return value
