import torch
from collections.abc import Mapping


def _config_value(config, key, default):
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def get_t_distribution(model_config, n_buckets: int = 10000):
    timestep_sample_method = _config_value(model_config, 'timestep_sample_method', 'logit_normal')
    if timestep_sample_method == 'logit_normal':
        dist = torch.distributions.normal.Normal(0, 1)
    elif timestep_sample_method == 'uniform':
        dist = torch.distributions.uniform.Uniform(0, 1)
    else:
        raise NotImplementedError()
    if n_buckets < 2:
        raise ValueError(f'n_buckets must be at least 2, got {n_buckets}')
    delta = 1 / n_buckets
    min_quantile = delta
    max_quantile = 1 - delta
    quantiles = torch.linspace(min_quantile, max_quantile, n_buckets)
    t = dist.icdf(quantiles)
    if timestep_sample_method == 'logit_normal':
        sigmoid_scale = float(_config_value(model_config, 'sigmoid_scale', 1.0))
        if sigmoid_scale <= 0:
            raise ValueError(f'sigmoid_scale must be positive, got {sigmoid_scale}')
        t = t * sigmoid_scale
        t = torch.sigmoid(t)
    min_t = float(_config_value(model_config, 'min_t', 0.0))
    max_t = float(_config_value(model_config, 'max_t', 1.0))
    if not 0.0 <= min_t < max_t <= 1.0:
        raise ValueError(f'Expected 0 <= min_t < max_t <= 1, got min_t={min_t}, max_t={max_t}')
    return min_t + (max_t - min_t) * t


def sample_scheduler_timestep_ids(scheduler, t_distribution: torch.Tensor, batch_size: int) -> torch.Tensor:
    if batch_size <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}')
    if t_distribution.ndim != 1 or t_distribution.numel() == 0:
        raise ValueError('t_distribution must be a non-empty 1D tensor')
    bucket_ids = torch.randint(0, t_distribution.numel(), (batch_size,))
    target_sigmas = t_distribution.detach().cpu()[bucket_ids]
    scheduler_sigmas = scheduler.sigmas.detach().cpu().float()
    return (scheduler_sigmas[:, None] - target_sigmas[None, :]).abs().argmin(dim=0)
