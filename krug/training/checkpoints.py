"""Model-only exports. The modality features are fixed, even during BF16 training."""
from safetensors.torch import save_file
import torch

FEATURE = "task_text_features"
PROJECTION = "task_text_projection.weight"


def place_stage1(model, device):
    features = model.dit.task_text_features.detach().to(device=device, dtype=torch.float32)
    model.to(device=device, dtype=torch.bfloat16)
    model.dit.task_text_features = features
    return model


def export_stage1(model, path):
    state = {k: v.detach().cpu().contiguous() for k, v in model.dit.state_dict().items()}
    if state[FEATURE].dtype != torch.float32:
        raise ValueError("Expected the original FP32 task features")
    state[PROJECTION] = state[PROJECTION].float()
    save_file(state, str(path))
    save_file({k: state[k] for k in (FEATURE, PROJECTION)}, str(
        path.with_name(path.stem+'-conditioning.safetensors')))
