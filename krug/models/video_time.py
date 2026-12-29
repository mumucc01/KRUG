import torch
from krug.models.video_backbone import sinusoidal_embedding_1d


def _separated_timestep_embedding(dit, latents, timestep):
    batch_size = latents.shape[0]
    timestep = timestep.to(device=latents.device, dtype=latents.dtype).flatten()
    if timestep.numel() == 1 and batch_size != 1:
        timestep = timestep.expand(batch_size)
    elif timestep.numel() != batch_size:
        raise ValueError(f'Timestep batch {timestep.numel()} does not match latent batch {batch_size}.')
    (patch_height, patch_width) = dit.patch_size[-2:]
    if latents.shape[3] % patch_height or latents.shape[4] % patch_width:
        raise ValueError(
            f'Latent spatial shape {tuple(latents.shape[-2:])} is not divisible by DiT patch {(patch_height, patch_width)}.')
    tokens_per_frame = latents.shape[3] // patch_height * (latents.shape[4] // patch_width)
    clean_timestep = torch.zeros(batch_size, 1, tokens_per_frame, dtype=latents.dtype, device=latents.device)
    noisy_timestep = timestep[:, None, None].expand(batch_size, latents.shape[2] - 1, tokens_per_frame)
    token_timestep = torch.cat([clean_timestep, noisy_timestep], dim=1).reshape(batch_size, -1)
    token_embedding = sinusoidal_embedding_1d(
        dit.freq_dim, token_timestep.flatten()).reshape(
        batch_size, token_timestep.shape[1], dit.freq_dim)
    return dit.time_embedding(token_embedding)
