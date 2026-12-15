from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Optional
import torch
from safetensors import safe_open
import krug.models.video_action as video_action_module
from krug.models.video_action import VideoActionModel, ModelConfig, WAN_TASK_TEXT_FEATURES_KEY, WAN_TASK_TEXT_PROJECTION_KEY
from krug.models.wan_model import WanVideoModel
LOGGER = logging.getLogger(__name__)
TASK_TEXT_KEYS = (WAN_TASK_TEXT_FEATURES_KEY, WAN_TASK_TEXT_PROJECTION_KEY)


class CombinedVideoModel(WanVideoModel):

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, vae_path: str, config_path: Optional[str] = None, device: str = 'cuda', precision: str ='bfloat16', expected_num_tensors: Optional[int]=None) -> 'CombinedVideoModel':
        checkpoint = Path(str(checkpoint_path))
        if checkpoint.suffix != '.safetensors' or not checkpoint.is_file():
            raise FileNotFoundError(
                f'Model requires the combined epoch safetensors checkpoint, got {checkpoint}')
        if config_path is None:
            raise ValueError('Model requires model.wan.config_path')
        config_file = Path(str(config_path)) / 'config.json'
        if not config_file.is_file():
            raise FileNotFoundError(f'WAN config.json not found: {config_file}')
        with config_file.open('r', encoding='utf-8') as handle:
            model_config = json.load(handle)
        model = cls(model_config=model_config, vae_path=vae_path, device=device, precision=precision)
        target_state = model.wan_model.state_dict()
        expected_backbone_count = len(
            target_state) if expected_num_tensors is None else int(expected_num_tensors)
        loaded: list[str] = []
        with safe_open(str(checkpoint), framework='pt', device='cpu') as source:
            source_keys = set(source.keys())
            task_keys = set(TASK_TEXT_KEYS)
            missing_task_keys = sorted(task_keys - source_keys)
            if missing_task_keys:
                raise RuntimeError(
                    f'Combined epoch checkpoint is missing task-conditioning tensors: {missing_task_keys}')
            backbone_keys = source_keys - task_keys
            if len(backbone_keys) != expected_backbone_count:
                raise RuntimeError(
                    f'Combined checkpoint has {len(backbone_keys)} WAN tensors ({len(source_keys)} total), expected {expected_backbone_count}')
            missing = sorted(set(target_state) - backbone_keys)
            unexpected = sorted(backbone_keys - set(target_state))
            if missing or unexpected:
                raise RuntimeError(
                    f'Combined checkpoint WAN key mismatch: missing={missing[:8]} unexpected={unexpected[:8]}')
            with torch.no_grad():
                for (name, target) in target_state.items():
                    value = source.get_tensor(name)
                    if tuple(value.shape) != tuple(target.shape):
                        raise RuntimeError(
                            f'WAN tensor shape mismatch for {name}: source={tuple(value.shape)} target={tuple(target.shape)}')
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
                    loaded.append(name)
                    del value
        model.wan_load_report = {
            'source': str(checkpoint),
            'source_tensor_count': len(source_keys),
            'loaded_tensor_count': len(loaded),
            'ignored_source_keys': sorted(TASK_TEXT_KEYS),
            'format': 'action_query_combined_checkpoint'}
        LOGGER.info('Model WAN load report: %s', model.wan_load_report)
        return model


def _load_combined_task_text_conditioning(path: str, *, expected_num_tasks: int = 5, expected_text_dim: int = 4096, expected_model_dim: int=3072, allow_extra_keys: bool=False) -> dict[str, torch.Tensor]:
    del allow_extra_keys
    return _BASE_TASK_TEXT_LOADER(path, expected_num_tasks=expected_num_tasks,
                                  expected_text_dim=expected_text_dim, expected_model_dim=expected_model_dim, allow_extra_keys=True)


_BASE_TASK_TEXT_LOADER = video_action_module.load_wan_task_text_conditioning


class ActionQueryModel(VideoActionModel):

    def __init__(self, config: ModelConfig):
        if not bool(config.wan_frozen):
            raise ValueError('Model requires wan_frozen=true')
        if config.video_training_strategy != 'flow_matching':
            raise ValueError('Model requires standard flow_matching training')
        if config.joint_attention_mode != 'full_bidirectional':
            raise ValueError('Model preserves full_bidirectional joint attention')
        original_wan_wrapper = video_action_module.WanVideoModel
        original_task_loader = video_action_module.load_wan_task_text_conditioning
        video_action_module.WanVideoModel = CombinedVideoModel
        video_action_module.load_wan_task_text_conditioning = _load_combined_task_text_conditioning
        try:
            super().__init__(config)
        finally:
            video_action_module.WanVideoModel = original_wan_wrapper
            video_action_module.load_wan_task_text_conditioning = original_task_loader
        report = getattr(self.video_model, 'wan_load_report', None)
        if not isinstance(report, dict) or int(report.get('loaded_tensor_count', -1)) != 825:
            raise RuntimeError(f'Model did not load exactly 825 WAN tensors: {report}')
        task_report = self.wan_task_text_conditioning_load_report
        if not isinstance(task_report, dict) or int(task_report.get('loaded_tensor_count', -1)) != 2:
            raise RuntimeError(f'Model did not load both task-conditioning tensors: {task_report}')
        wan_trainable = [
            name for (
                name,
                parameter) in self.video_model.wan_model.named_parameters() if parameter.requires_grad]
        if wan_trainable:
            raise RuntimeError(f'Model frozen WAN still has trainable parameters: {wan_trainable[:8]}')
        projection = getattr(self.video_model.wan_model, 'task_text_projection', None)
        if projection is None or projection.weight.requires_grad:
            raise RuntimeError('Model task_text_projection.weight must be frozen')
        action_parameters = list(self.action_expert.named_parameters())
        frozen_action = [name for (name, parameter) in action_parameters if not parameter.requires_grad]
        if not action_parameters or frozen_action:
            raise RuntimeError(f'Model Action Expert must be fully trainable; frozen={frozen_action[:8]}')
        self.action_query_contract: dict[str,
                                         Any] = {'wan_checkpoint_format': report['format'],
                                                 'wan_loaded_tensor_count': report['loaded_tensor_count'],
                                                 'task_conditioning_loaded_tensor_count': task_report['loaded_tensor_count'],
                                                 'wan_frozen': True,
                                                 'task_text_projection_frozen': True,
                                                 'action_initialization': 'constructor_random_no_warmstart',
                                                 'action_trainable_parameter_tensors': len(action_parameters),
                                                 'condition_latent': 'clean',
                                                 'condition_flow_target': 'zero',
                                                 'condition_token_timestep': 'shared_sampled_video_timestep',
                                                 'future_token_timestep': 'shared_sampled_video_timestep'}
        LOGGER.info('Model contract: %s', self.action_query_contract)
