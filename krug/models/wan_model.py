import torch
import torch.nn as nn
from typing import Optional, Dict, Any
import os
import json
from krug.utils.strict_loading import load_state_dict_strictly
from krug.wan.modules.model import WanModel
from krug.wan.modules.vae import VideoVAE
try:
    from safetensors.torch import load_file as safe_load_file
except Exception:
    safe_load_file = None


def _strip_known_prefixes_for_wan(sd: Dict[str, torch.Tensor],
                                  target_model: nn.Module) -> Dict[str, torch.Tensor]:
    if not isinstance(sd, dict):
        return sd
    if not any((k.startswith('dit.') for k in sd.keys())):
        return sd
    return {k[4:] if k.startswith('dit.') else k: v for (k, v) in sd.items()}


class WanVideoModel(nn.Module):

    def __init__(self, model_config: Dict[str, Any], vae_path: str,
                 device: str = 'cuda', precision: str = 'bfloat16'):
        super().__init__()
        self.device = torch.device(device)
        self.precision = {
            'float32': torch.float32,
            'float16': torch.float16,
            'bfloat16': torch.bfloat16}[precision]
        self.wan_model = WanModel(**model_config)
        nn.Module.to(self.wan_model, device=self.device, dtype=self.precision)
        self.wan_model.time_embedding.float()
        self.wan_model.time_projection.float()
        self.wan_model.head.float()
        for layer in self.wan_model.modules():
            if isinstance(layer, nn.LayerNorm):
                layer.float()
        self.vae = VideoVAE(vae_pth=vae_path, device=self.device)

    def encode_video(self, video_pixels: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.vae.encode(video_pixels)

    def decode_video(self, video_latents: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            video_pixels = []
            for i in range(video_latents.shape[0]):
                pixels = self.vae.decode([video_latents[i]])[0]
                video_pixels.append(pixels)
            result = torch.stack(video_pixels, dim=0)
            return result

    @classmethod
    def from_config(cls, config_path: str, vae_path: str, device: str = 'cuda',
                    precision: str = 'bfloat16') -> 'WanVideoModel':
        config_json_path = os.path.join(config_path, 'config.json')
        if not os.path.exists(config_json_path):
            raise FileNotFoundError(f'WAN config.json not found at {config_json_path}')
        with open(config_json_path, 'r') as f:
            model_config = json.load(f)
        return cls(model_config=model_config, vae_path=vae_path, device=device, precision=precision)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, vae_path: str, config_path: Optional[str] = None, device: str = 'cuda', precision: str ='bfloat16', expected_num_tensors: Optional[int]=None) -> 'WanVideoModel':
        if config_path is None:
            config_path = checkpoint_path
        config_json_path = os.path.join(config_path, 'config.json')
        if not os.path.exists(config_json_path):
            raise FileNotFoundError(f'WAN config.json not found at {config_json_path}')
        with open(config_json_path, 'r') as f:
            model_config = json.load(f)
        model = cls(model_config=model_config, vae_path=vae_path, device=device, precision=precision)
        checkpoint_path = str(checkpoint_path)
        if checkpoint_path.endswith('.pt'):
            checkpoint_state_dict = torch.load(checkpoint_path, map_location='cpu')
            if isinstance(checkpoint_state_dict, dict) and 'model' in checkpoint_state_dict:
                wan_state_dict = checkpoint_state_dict['model']
            else:
                wan_state_dict = checkpoint_state_dict
        elif checkpoint_path.endswith('.bin') or checkpoint_path.endswith('.safetensors'):
            if checkpoint_path.endswith('.safetensors'):
                if safe_load_file is None:
                    raise RuntimeError("safetensors not available. Please 'pip install safetensors'.")
                wan_state_dict = safe_load_file(checkpoint_path, device='cpu')
            else:
                loaded = torch.load(checkpoint_path, map_location='cpu')
                if isinstance(loaded, dict) and ('state_dict' in loaded or 'model' in loaded):
                    wan_state_dict = loaded.get('state_dict', loaded.get('model'))
                else:
                    wan_state_dict = loaded
        else:
            loaded_model = WanModel.from_pretrained(checkpoint_path)
            wan_state_dict = loaded_model.state_dict()
        wan_state_dict = _strip_known_prefixes_for_wan(wan_state_dict, model.wan_model)
        load_state_dict_strictly(
            model.wan_model,
            wan_state_dict,
            source=checkpoint_path,
            expected_num_tensors=expected_num_tensors)
        return model
