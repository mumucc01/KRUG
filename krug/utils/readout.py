from __future__ import annotations
import torch
import torch.nn.functional as F


def parameter_free_video_readout(action_query: torch.Tensor, video_key: torch.Tensor, video_value: torch.Tensor,
                                 *, future_valid_mask: torch.Tensor, condition_token_count: int) -> torch.Tensor:
    if action_query.ndim != 4 or video_key.ndim != 4 or video_value.ndim != 4:
        raise ValueError('Readout Q/K/V must be [B,L,H,D]')
    if condition_token_count <= 0 or condition_token_count >= video_key.shape[1]:
        raise ValueError('condition_token_count must split condition and future tokens')
    future_key = video_key[:, condition_token_count:]
    future_value = video_value[:, condition_token_count:]
    if future_valid_mask.shape != future_key.shape[:2]:
        raise ValueError(
            f'Future mask shape {tuple(future_valid_mask.shape)} does not match future K/V {tuple(future_key.shape[:2])}')
    if not bool(future_valid_mask.any(dim=1).all().item()):
        raise ValueError('Every sample must contain at least one valid future video token')
    q = action_query.transpose(1, 2)
    k = future_key.transpose(1, 2)
    v = future_value.transpose(1, 2)
    mask = future_valid_mask[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
