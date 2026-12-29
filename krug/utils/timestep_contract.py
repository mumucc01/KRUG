import torch


def shared_video_timesteps(timestep: torch.Tensor, sequence_length: int) -> torch.Tensor:
    """Use the same sampled time for all student and teacher video tokens."""
    if timestep.ndim != 1:
        raise ValueError('Expected one video timestep per sample')
    return timestep[:, None].expand(-1, sequence_length)
