from __future__ import annotations
import torch


def _scheduler_per_sample(scheduler_fn, *batched_inputs, timestep):
    batch_size = batched_inputs[0].shape[0]
    if timestep.numel() == 1 or batch_size == 1:
        return scheduler_fn(*batched_inputs, timestep)
    if timestep.numel() != batch_size:
        raise ValueError(f'Timestep batch {timestep.numel()} does not match input batch {batch_size}.')
    outputs = [scheduler_fn(*(value[index:index + 1] for value in batched_inputs),
                            timestep[index:index + 1]) for index in range(batch_size)]
    return torch.cat(outputs, dim=0)


def _training_weight_per_sample(pipe, timestep, error):
    weights = [
        pipe.scheduler.training_weight(
            value.reshape(1)).to(
            device=error.device,
            dtype=error.dtype) for value in timestep.flatten()]
    weights = torch.stack([weight.reshape(()) for weight in weights])
    return weights.reshape(weights.shape[0], *[1] * (error.ndim - 1))


def _global_valid_count(local_valid_elements):
    global_valid_elements = local_valid_elements.detach().clone()
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(global_valid_elements, op=torch.distributed.ReduceOp.SUM)
        world_size = torch.distributed.get_world_size()
    return (global_valid_elements, world_size)


def FlowMatchSFTLoss(pipe, **inputs):
    if 'lora' in inputs:
        pipe.clear_lora(verbose=0)
        pipe.load_lora(pipe.dit, state_dict=inputs['lora'], hotload=True, verbose=0)
    max_timestep_boundary = int(inputs.get('max_timestep_boundary', 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get('min_timestep_boundary', 0) * len(pipe.scheduler.timesteps))
    input_latents = inputs['input_latents']
    if input_latents.ndim < 1 or input_latents.shape[0] <= 0:
        raise ValueError(
            f'input_latents must have a positive batch dimension, got {tuple(input_latents.shape)}.')
    batch_size = int(input_latents.shape[0])
    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (batch_size,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    noise = torch.randn_like(input_latents) * inputs.get('noise_scale', 1.0)
    inputs['latents'] = _scheduler_per_sample(
        pipe.scheduler.add_noise, input_latents, noise, timestep=timestep)
    training_target = _scheduler_per_sample(
        pipe.scheduler.training_target,
        input_latents,
        noise,
        timestep=timestep)
    if 'first_frame_latents' in inputs:
        inputs['latents'][:, :, 0:1] = inputs['first_frame_latents']
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    if 'first_frame_latents' in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]
    error = (noise_pred.float() - training_target.float()).pow(2)
    error = error * _training_weight_per_sample(pipe, timestep, error)
    valid_mask = inputs.get('target_latent_valid_mask')
    if valid_mask is None:
        valid_elements = torch.tensor(float(error.numel()), device=error.device, dtype=error.dtype)
        masked_fraction = torch.zeros((), device=error.device)
        weighted_error_sum = error.sum()
    else:
        valid_mask = valid_mask.to(device=error.device, dtype=error.dtype)
        while valid_mask.ndim < error.ndim:
            valid_mask = valid_mask.unsqueeze(-1)
        if valid_mask.ndim != error.ndim:
            raise ValueError(
                f'target_latent_valid_mask rank mismatch: mask={tuple(valid_mask.shape)}, error={tuple(error.shape)}')
        if valid_mask.shape[0] != error.shape[0] or valid_mask.shape[2] != error.shape[2]:
            raise ValueError(
                f'target_latent_valid_mask shape mismatch: mask={tuple(valid_mask.shape)}, error={tuple(error.shape)}')
        weighted_error = error * valid_mask
        valid_elements = valid_mask.expand_as(error).sum()
        total_elements = torch.tensor(float(error.numel()), device=error.device)
        masked_fraction = 1.0 - valid_elements / total_elements.clamp_min(1.0)
        weighted_error_sum = weighted_error.sum()
    (global_valid_elements, world_size) = _global_valid_count(valid_elements)
    loss = weighted_error_sum * world_size / global_valid_elements.clamp_min(1.0)
    pipe._last_loss_metrics = {
        'valid_loss_elements': valid_elements.detach(),
        'global_valid_loss_elements': global_valid_elements.detach(),
        'masked_fraction': masked_fraction.detach(),
        'all_padding_target': (
            global_valid_elements <= 0).detach(),
        'sampled_timestep_count': torch.tensor(
            batch_size,
            device=error.device)}
    return loss
