import torch
from torch import nn
from safetensors.torch import load_file
from krug.models.video_vae import WanVideoVAE38
from krug.models.text_encoder import WanTextEncoder, HuggingfaceTokenizer


def read_weights(path):
    if path.endswith('.safetensors'):
        return load_file(path, device='cpu')
    return torch.load(path, map_location='cpu', weights_only=True)


class InputEncoders(nn.Module):

    def __init__(self, vae_path, text_path, tokenizer_path):
        super().__init__()
        self.vae = WanVideoVAE38()
        state = read_weights(vae_path)
        state = state.get('model_state', state)
        if not all((k.startswith('model.') for k in state)):
            state = {'model.' + k: v for (k, v) in state.items()}
        self.vae.load_state_dict(state, strict=True)
        self.text_encoder = WanTextEncoder()
        self.text_encoder.load_state_dict(read_weights(text_path), strict=True)
        self.tokenizer = HuggingfaceTokenizer(tokenizer_path, seq_len=512, clean='whitespace')
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, batch, device, dtype):
        (video, condition, valid) = (batch['video'], batch['condition'], batch['video_valid'])
        if video.ndim != 5 or video.shape[2] != 3 or condition.shape != video[:, 0].shape:
            raise ValueError('Expected video [B,T,3,H,W] and condition [B,3,H,W]')
        (b, t, c, h, w) = video.shape
        if t % 4 != 1 or h % 32 or w % 32 or (not torch.equal(condition, video[:, 0])):
            raise ValueError('Invalid video geometry or condition frame')
        if valid.shape != (b, t) or valid.dtype != torch.bool or (not bool(valid[:, 0].all())):
            raise ValueError('Expected video_valid bool [B,T] with a valid condition frame')
        task_ids = torch.as_tensor(batch['modality_id'], device=device, dtype=torch.long)
        if task_ids.shape != (b,) or bool(((task_ids < 0) | (task_ids > 4)).any()):
            raise ValueError('Expected modality IDs [B] in [0,4]')
        prompts = batch['instruction']
        if len(prompts) != b or any((not str(x).strip() for x in prompts)):
            raise ValueError('Expected one nonempty instruction per sample')
        latent = self.vae.encode(
            (video.permute(
                0,
                2,
                1,
                3,
                4) *
                2 -
                1).to(
                device=device,
                dtype=dtype),
            device=device,
            tiled=False).to(dtype)
        first = self.vae.encode(
            (condition.unsqueeze(2) *
             2 -
             1).to(
                device=device,
                dtype=dtype),
            device=device,
            tiled=False).to(dtype)
        (ids, mask) = self.tokenizer(prompts, return_mask=True, add_special_tokens=True)
        (ids, mask) = (ids.to(device), mask.to(device))
        context = self.text_encoder(ids, mask)
        for (index, length) in enumerate(mask.gt(0).sum(1)):
            context[index, int(length):] = 0
        latent_valid = valid[:, 1:].reshape(b, (t - 1) // 4, 4).all(-1)
        return {'input_latents': latent, 'first_frame_latents': first, 'context': context, 'generation_task_id': task_ids,
                'target_latent_valid_mask': latent_valid.to(device=device, dtype=torch.float32).view(b, 1, -1, 1, 1)}
