from __future__ import annotations
import copy
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import krug.models.distillation_base as distillation_base_module
from krug.models.video_action import VideoActionModel, ModelConfig, install_wan_task_text_conditioning, load_wan_task_text_conditioning, normalize_wan_task_ids
from krug.models.distillation_base import FrozenTeacherPrefix, DistillationBase
from krug.utils.common import sample_scheduler_timestep_ids
from krug.utils.distillation_contract import what_loss_weight
from krug.wan.modules.model import WanModel
from krug.wan.modules.attention import flash_attention
from krug.wan.modules.model import rope_apply
from krug.utils.readout import parameter_free_video_readout
LOGGER = logging.getLogger(__name__)
RGB_TASK_ID = 0


def _value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


class StudentClonedFrozenTeacherPrefix(nn.Module):
    _time_embedding = FrozenTeacherPrefix._time_embedding
    forward_readouts = FrozenTeacherPrefix.forward_readouts

    def __init__(self, config: Any, max_alignment_layer: int, device: torch.device) -> None:
        super().__init__()
        self.max_alignment_layer = int(max_alignment_layer)
        precision_name = str(_value(config, 'precision', 'bfloat16'))
        precision_map = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}
        if precision_name not in precision_map:
            raise ValueError(f'Unsupported Teacher precision={precision_name!r}')
        self.precision = precision_map[precision_name]
        config_file = Path(str(_value(config, 'config_path'))) / 'config.json'
        if not config_file.is_file():
            raise FileNotFoundError(f'Teacher WAN config not found: {config_file}')
        with config_file.open('r', encoding='utf-8') as handle:
            model_config = json.load(handle)
        source_num_layers = int(model_config['num_layers'])
        if self.max_alignment_layer >= source_num_layers:
            raise ValueError(
                f'Teacher alignment layer {self.max_alignment_layer} exceeds source layer count {source_num_layers}')
        model_config['num_layers'] = self.max_alignment_layer + 1
        self.wan = WanModel(**model_config)
        del self.wan.head
        nn.Module.to(self.wan, device=device, dtype=self.precision)
        self.wan.time_embedding.float()
        self.wan.time_projection.float()
        for layer in self.wan.modules():
            if isinstance(layer, nn.LayerNorm):
                layer.float()
        scaffold = str(_value(config, 'task_text_conditioning_path'))
        task_state = load_wan_task_text_conditioning(
            scaffold, expected_num_tasks=5, expected_text_dim=int(
                self.wan.text_dim), expected_model_dim=int(
                self.wan.dim))
        install_wan_task_text_conditioning(self.wan, task_state)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.synchronized = False
        self.eval()

    def train(self, mode: bool = True):
        nn.Module.train(self, False)
        return self

    @torch.no_grad()
    def synchronize_from_student(self, student_wan: nn.Module) -> dict[str, Any]:
        source = student_wan.state_dict()
        target = self.wan.state_dict()
        missing = sorted(set(target) - set(source))
        shape_mismatches = [
            name for name in sorted(
                set(target) & set(source)) if tuple(
                target[name].shape) != tuple(
                source[name].shape)]
        if missing or shape_mismatches:
            raise RuntimeError(
                f'Teacher/Student synchronization contract failed: missing={missing[:8]} shape_mismatches={shape_mismatches[:8]}')
        for (name, destination) in target.items():
            destination.copy_(source[name].to(device=destination.device, dtype=destination.dtype))
        unequal = [
            name for (
                name,
                destination) in target.items() if not torch.equal(
                destination,
                source[name].to(
                    device=destination.device,
                    dtype=destination.dtype))]
        if unequal:
            raise RuntimeError(f'Teacher copy verification failed: {unequal[:8]}')
        self.synchronized = True
        return {'mode': 'copy_strict_loaded_student_to_unregistered_teacher_prefix', 'teacher_layer_range': [
            0, self.max_alignment_layer], 'copied_tensor_count': len(target), 'verified_equal_tensor_count': len(target), 'teacher_head_present': False}


class DistillationModel(DistillationBase):

    def __init__(self, config: ModelConfig, runtime_config: Any) -> None:
        stage_config = _value(runtime_config, 'distillation')
        if stage_config is None:
            raise ValueError('Missing top-level distillation configuration')
        if config.joint_attention_mode != 'full_bidirectional':
            raise ValueError('Model requires full_bidirectional Student/Action attention')
        if config.video_training_strategy != 'flow_matching':
            raise ValueError('Model requires flow_matching')
        if not config.wan_task_text_conditioning_path:
            raise ValueError('Model requires five-modal task-text conditioning')
        if len(config.wan_task_probabilities or []) != 5:
            raise ValueError('Supply task probabilities for each modality')
        task_path = str(config.wan_task_text_conditioning_path)
        task_probabilities = list(config.wan_task_probabilities)
        student_config = copy.copy(config)
        student_config.wan_task_embedding_path = None
        student_config.wan_task_text_conditioning_path = None
        student_config.wan_task_id = None
        student_config.wan_task_probabilities = None
        proxy = {
            'distillation_base': {
                'timestep_conditioning': {
                    'mode': 'teacher_ti2v_student_shared_all_video_tokens'}, 'teacher': _value(
                    stage_config, 'teacher'), 'distillation': _value(
                    stage_config, 'distillation')}}
        original_teacher = distillation_base_module.FrozenTeacherPrefix
        distillation_base_module.FrozenTeacherPrefix = StudentClonedFrozenTeacherPrefix
        try:
            super().__init__(student_config, proxy)
        finally:
            distillation_base_module.FrozenTeacherPrefix = original_teacher
        distillation_config = _value(stage_config, 'distillation')
        self.tensorboard_logging_layers = tuple(
            (int(value) for value in _value(
                distillation_config, 'tensorboard_logging_layers', [1, 8, 15, 22, 28])))
        if tuple(sorted(set(self.tensorboard_logging_layers))) != self.tensorboard_logging_layers:
            raise ValueError('tensorboard_logging_layers must be a sorted unique layer list')
        if not set(self.tensorboard_logging_layers).issubset(self.alignment_layers):
            raise ValueError('Every TensorBoard layer must be included in alignment_layers')
        self.config.wan_task_text_conditioning_path = task_path
        self.config.wan_task_probabilities = task_probabilities
        task_state = load_wan_task_text_conditioning(
            task_path, expected_num_tasks=5, expected_text_dim=int(
                self.video_model.wan_model.text_dim), expected_model_dim=int(
                self.video_model.wan_model.dim))
        projection = install_wan_task_text_conditioning(self.video_model.wan_model, task_state)
        for parameter in projection.parameters():
            parameter.requires_grad_(False)
        if hasattr(self, 'wan_task_probabilities'):
            delattr(self, 'wan_task_probabilities')
        probabilities = torch.tensor(task_probabilities, dtype=torch.float64)
        self.register_buffer('wan_task_probabilities', probabilities / probabilities.sum(), persistent=True)
        self.wan_task_text_conditioning_load_report = {
            'path': task_path,
            'loaded_tensor_count': 2,
            'task_text_features_frozen_buffer': True,
            'task_text_projection_frozen': True}
        self._teacher_synchronized = False
        self.paired_distillation_contract = {
            'student_task_id': RGB_TASK_ID,
            'teacher_aux_task_ids': [
                1,
                2,
                3,
                4],
            'teacher_student_shared_timestep_and_noise': True,
            'teacher_attention': 'wan_self_attention_only',
            'student_action_attention': 'full_bidirectional',
            'student_readout_query_detached': False,
            'teacher_readout_query_detached': True,
            'task_text_projection_frozen': True,
            'distillation_layers': list(
                self.alignment_layers),
            'tensorboard_logging_layers': list(
                self.tensorboard_logging_layers)}
        if any((key.startswith('_frozen_teacher_prefix') for key in self.state_dict())):
            raise RuntimeError('Frozen Teacher leaked into the registered checkpoint state')

    @torch.no_grad()
    def synchronize_teacher_from_student(self) -> dict[str, Any]:
        report = self.frozen_teacher_prefix.synchronize_from_student(self.video_model.wan_model)
        self._teacher_synchronized = True
        self.paired_distillation_contract['teacher_sync'] = report
        LOGGER.info('Model Teacher synchronization complete: %s', report)
        return report

    def inference_step(self, first_frame: torch.Tensor, state: torch.Tensor = None, num_inference_steps: int = 50, language_embeddings: Optional[torch.Tensor] =None, vlm_inputs: Optional[dict[str, torch.Tensor]]=None, video_task_ids: Optional[torch.Tensor]=None, video_schedule_shift: float=1.0, action_schedule_shift: float=1.0):
        rgb_ids = torch.zeros(first_frame.shape[0], device=first_frame.device, dtype=torch.long)
        return VideoActionModel.inference_step(self, first_frame=first_frame, state=state, num_inference_steps=num_inference_steps, language_embeddings=language_embeddings,
                                               vlm_inputs=None, video_task_ids=rgb_ids, video_schedule_shift=video_schedule_shift, action_schedule_shift=action_schedule_shift)

    def training_step(self, first_frame: torch.Tensor, video_frames: torch.Tensor, state: torch.Tensor = None, actions: torch.Tensor = None, language_embeddings: Optional[torch.Tensor] =None, vlm_inputs: Optional[dict[str, torch.Tensor]]=None, video_task_ids: Optional[torch.Tensor]=None, return_dict: bool=True) -> dict[str, torch.Tensor]:
        has_teacher = bool(vlm_inputs is not None and vlm_inputs.get('teacher_video_frames')
                           is not None and (vlm_inputs.get('video_valid_pixel_mask') is not None))
        if not has_teacher:
            raise ValueError('Paired multimodal teacher frames and validity masks are required')
        if not self._teacher_synchronized:
            raise RuntimeError('Teacher must be synchronized after the initialization strict load')
        teacher_frames = vlm_inputs['teacher_video_frames']
        pixel_mask = vlm_inputs['video_valid_pixel_mask']
        if video_task_ids is None:
            raise ValueError('Paired batches require auxiliary Teacher task IDs')
        batch_size = video_frames.shape[0]
        teacher_task_ids = normalize_wan_task_ids(
            video_task_ids, batch_size=batch_size, num_tasks=5, device=self.device)
        if bool(((teacher_task_ids < 1) | (teacher_task_ids > 4)).any().item()):
            raise ValueError('Paired Teacher task IDs must be Depth/Normal/Seg/Flow (1..4)')
        student_task_ids = torch.zeros_like(teacher_task_ids)
        first_frame_norm = (first_frame * 2.0 - 1.0).unsqueeze(2)
        student_future = (video_frames * 2.0 - 1.0).permute(0, 2, 1, 3, 4)
        teacher_future = (teacher_frames * 2.0 - 1.0).permute(0, 2, 1, 3, 4)
        if student_future.shape != teacher_future.shape:
            raise ValueError('Student RGB and Teacher auxiliary videos must match in shape')
        with torch.no_grad():
            condition_latent = self.video_model.encode_video(first_frame_norm.to(self.dtype))
            student_clean = self.video_model.encode_video(
                torch.cat([first_frame_norm, student_future], dim=2).to(self.dtype))
            teacher_clean = self.video_model.encode_video(
                torch.cat([first_frame_norm, teacher_future], dim=2).to(self.dtype))
        timestep_id = sample_scheduler_timestep_ids(
            self.fm_train_scheduler, self.training_t_distribution, batch_size)
        video_timestep = self.fm_train_scheduler.timesteps[timestep_id].to(
            dtype=self.dtype, device=self.device)
        sigma = self.fm_train_scheduler.sigmas[timestep_id].to(
            dtype=self.dtype, device=self.device).view(
            batch_size, 1, 1, 1, 1)
        shared_noise = torch.randn_like(student_clean, dtype=self.dtype)
        student_noisy = student_clean * (1 - sigma) + shared_noise * sigma
        teacher_noisy = teacher_clean * (1 - sigma) + shared_noise * sigma
        student_noisy[:, :, 0:1] = condition_latent
        teacher_noisy[:, :, 0:1] = condition_latent
        video_target = shared_noise - student_clean
        video_target[:, :, 0:1] = 0
        student_tokens = self.video_module.prepare_input(student_noisy.to(self.dtype))
        timestep_id_action = sample_scheduler_timestep_ids(
            self.fm_train_scheduler_action, self.training_t_distribution, batch_size)
        action_timestep = self.fm_train_scheduler_action.timesteps[timestep_id_action].to(
            dtype=self.dtype, device=self.device)
        sigma_action = self.fm_train_scheduler_action.sigmas[timestep_id_action].to(
            dtype=self.dtype, device=self.device).view(batch_size, 1, 1)
        action_noise = torch.randn_like(actions, dtype=self.dtype)
        noisy_actions = actions * (1 - sigma_action) + action_noise * sigma_action
        action_target = action_noise - actions
        registers = self.action_expert.registers.expand(
            batch_size, -1, -1) if self.action_expert.registers is not None else None
        action_tokens = self.action_expert.input_encoder(
            state.unsqueeze(1).to(self.dtype), noisy_actions, registers)
        video_seq_len = student_tokens.shape[1]
        shared_video_token_timestep = video_timestep[:, None].expand(batch_size, video_seq_len)
        (video_head_time, video_adaln) = self.video_module.get_time_embedding(
            shared_video_token_timestep, video_seq_len, task_id=student_task_ids)
        (action_head_time, action_adaln) = self.action_module.get_time_embedding(
            action_timestep, action_tokens.shape[1])
        student_context = self.video_module.preprocess_t5_embeddings(language_embeddings)
        if video_seq_len != int(self.grid_sizes[0].prod().item()):
            raise ValueError('Student tokens do not match the WAN latent grid')
        future_valid_mask = self._future_valid_mask(pixel_mask, self.grid_sizes)
        selected_layers = distillation_base_module.select_alignment_layers(
            self.alignment_layers,
            mode=self.layer_sampling_mode,
            layers_per_step=self.layers_per_step,
            seed=self.layer_sampling_seed,
            step=self._distillation_step)
        selected_set = set(selected_layers)
        action_queries: dict[int, torch.Tensor] = {}
        student_readouts: dict[int, torch.Tensor] = {}
        with torch.autocast(device_type='cuda', dtype=self.video_model.precision):
            for layer_idx in range(self.config.num_layers):
                video_modulation = self.video_module.compute_adaln_modulation(video_adaln, layer_idx)
                action_modulation = self.action_module.compute_adaln_modulation(action_adaln, layer_idx)
                (student_tokens,
                 action_tokens,
                 action_query,
                 readout) = self._student_joint_attention_with_readout(student_tokens,
                                                                       action_tokens,
                                                                       video_modulation,
                                                                       action_modulation,
                                                                       layer_idx,
                                                                       future_valid_mask,
                                                                       capture_readout=layer_idx in selected_set)
                if action_query is not None and readout is not None:
                    action_queries[layer_idx] = action_query
                    student_readouts[layer_idx] = readout
                student_tokens = self.video_module.process_cross_attention(
                    student_tokens, video_adaln, layer_idx, student_context)
                student_tokens = self.video_module.process_ffn(student_tokens, video_modulation, layer_idx)
                action_tokens = self.action_module.process_ffn(action_tokens, action_modulation, layer_idx)
            video_pred = self.video_module.apply_output_head(student_tokens, video_head_time)
            action_pred_full = self.action_expert.decoder(action_tokens, action_head_time)
            action_end = action_pred_full.shape[1] - self.action_expert.config.num_registers
            action_pred = action_pred_full[:, 1:action_end]
            video_pred_masked = video_pred.clone()
            video_pred_masked[:, :, 0:1] = 0
            video_loss = F.mse_loss(video_pred_masked, video_target, reduction='mean')
            action_loss = F.mse_loss(action_pred, action_target, reduction='mean')
        with torch.no_grad():
            teacher_readouts = self.frozen_teacher_prefix.forward_readouts(
                teacher_noisy.to(
                    self.dtype),
                shared_video_token_timestep,
                language_embeddings,
                teacher_task_ids,
                action_queries,
                selected_layers,
                self.grid_sizes,
                future_valid_mask)
        layer_losses: dict[int, torch.Tensor] = {}
        for layer_idx in selected_layers:
            student_normalized = F.normalize(student_readouts[layer_idx].float(), dim=-1, eps=1e-06)
            teacher_normalized = F.normalize(teacher_readouts[layer_idx].float(), dim=-1, eps=1e-06)
            layer_losses[layer_idx] = (student_normalized - teacher_normalized).square().sum(dim=-1).mean()
        what_loss = torch.stack(list(layer_losses.values())).mean()
        lambda_what = what_loss_weight(
            self._distillation_step,
            zero_until_step=self.what_zero_until_step,
            warmup_end_step=self.what_warmup_end_step,
            maximum=self.lambda_what_max)
        weighted_what_loss = what_loss * lambda_what
        total_loss = self.config.video_loss_weight * video_loss + \
            self.config.action_loss_weight * action_loss + weighted_what_loss
        if not return_dict:
            return total_loss
        result: dict[str,
                     torch.Tensor] = {'total_loss': total_loss,
                                      'video_loss': video_loss,
                                      'action_loss': action_loss,
                                      'what_loss': what_loss,
                                      'weighted_what_loss': weighted_what_loss,
                                      'lambda_what': what_loss.detach().new_tensor(lambda_what),
                                      'selected_layer_count': what_loss.detach().new_tensor(len(selected_layers)),
                                      'video_timestep_mean': sigma.detach().float().mean(),
                                      'action_timestep_mean': sigma_action.detach().float().mean()}
        for layer_idx in self.tensorboard_logging_layers:
            result[f'what_layer_{layer_idx}_loss'] = layer_losses[layer_idx]
        return result

    def _student_joint_attention_with_readout(self, video_tokens: torch.Tensor, action_tokens: torch.Tensor, video_modulation: tuple[torch.Tensor, ...], action_modulation: tuple[
                                              torch.Tensor, ...], layer_idx: int, future_valid_mask: torch.Tensor, capture_readout: bool) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        block = self.video_model.wan_model.blocks[layer_idx]
        action_block = self.action_expert.blocks[layer_idx]
        norm_video = block.norm1(video_tokens).float() * \
            (1 + video_modulation[1].squeeze(2)) + video_modulation[0].squeeze(2)
        norm_action = action_block.norm1(
            action_tokens) * (1 + action_modulation[1].squeeze(2)) + action_modulation[0].squeeze(2)
        (batch_size, video_len, _) = norm_video.shape
        action_len = norm_action.shape[1]
        heads = block.self_attn.num_heads
        head_dim = block.self_attn.head_dim
        video_query = block.self_attn.norm_q(
            block.self_attn.q(norm_video)).view(
            batch_size, video_len, heads, head_dim)
        video_key = block.self_attn.norm_k(
            block.self_attn.k(norm_video)).view(
            batch_size, video_len, heads, head_dim)
        video_value = block.self_attn.v(norm_video).view(batch_size, video_len, heads, head_dim)
        action_qkv = torch.einsum('BTD,KNDE->KBTNE', norm_action, action_block.wan_action_qkv)
        action_query = action_block.wan_action_norm_q(
            action_qkv[0].flatten(-2)).view(batch_size, action_len, heads, head_dim)
        action_key = action_block.wan_action_norm_k(
            action_qkv[1].flatten(-2)).view(batch_size, action_len, heads, head_dim)
        action_value = action_qkv[2].view(batch_size, action_len, heads, head_dim)
        freqs = self.video_model.wan_model.freqs
        if freqs.device != video_tokens.device:
            freqs = freqs.to(video_tokens.device)
        video_query_rope = rope_apply(video_query, self.grid_sizes, freqs)
        video_key_rope = rope_apply(video_key, self.grid_sizes, freqs)
        selected_action_query = action_query[:,
                                             self.action_query_start:self.action_query_start + self.action_query_count]
        if selected_action_query.shape[1] != self.action_query_count:
            raise RuntimeError('Action token layout is incompatible with distillation_base readout')
        readout = None
        teacher_query = None
        if capture_readout:
            # Only the teacher sees a detached query. The student readout
            # stays differentiable with respect to the current action queries.
            teacher_query = selected_action_query.detach()
            condition_tokens = int(self.grid_sizes[0, 1].item() * self.grid_sizes[0, 2].item())
            readout = parameter_free_video_readout(
                selected_action_query,
                video_key_rope,
                video_value,
                future_valid_mask=future_valid_mask,
                condition_token_count=condition_tokens)
        joint_query = torch.cat([video_query_rope, action_query], dim=1)
        joint_key = torch.cat([video_key_rope, action_key], dim=1)
        joint_value = torch.cat([video_value, action_value], dim=1)
        joint_seq_lens = torch.full((batch_size,), video_len +
                                    action_len, dtype=torch.long, device=video_tokens.device)
        attended = flash_attention(
            q=joint_query,
            k=joint_key,
            v=joint_value,
            k_lens=joint_seq_lens,
            window_size=block.self_attn.window_size)
        attended_action = attended[:, video_len:]
        video_out = block.self_attn.o(attended[:, :video_len].flatten(2))
        action_out = action_block.wan_action_o(attended_action.flatten(2))
        with torch.amp.autocast('cuda', dtype=torch.float32):
            video_tokens = video_tokens + video_out * video_modulation[2].squeeze(2)
            action_tokens = action_tokens + action_out * action_modulation[2].squeeze(2)
        return (video_tokens, action_tokens, teacher_query, readout)
