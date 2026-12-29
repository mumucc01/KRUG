import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from accelerate import Accelerator
from krug.training.checkpoints import export_stage1
from krug.training.inputs import load_inputs, validate_distillation_batch
from krug.training.build import build_model
from krug.training.ema import ModelEMA


def training_settings(stage, path):
    settings = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(settings, dict):
        raise ValueError('Training settings must be a JSON object')
    if 'architecture' not in settings:
        return settings
    if stage != 'distilling':
        raise ValueError('A policy configuration can only be used for W2AD')
    from krug.policy import DEFAULT_CONFIG, policy_config
    policy = policy_config(None, config_path=path)
    base = json.loads(DEFAULT_CONFIG.with_name('distilling.json').read_text(encoding='utf-8'))
    ema = policy['model']['ema']
    loss = policy['what_distillation']
    warmup = loss['warmup']
    if (not ema['enabled'] or warmup['schedule'] != 'linear' or
            warmup['initial_weight'] != 0 or loss['rgb_only_weight'] != 0):
        raise ValueError('Expected EMA and a linear W2AD warmup on paired samples')
    for group in (policy['training'], policy['model']['loss_weights']):
        unknown = set(group) - set(base)
        if unknown:
            raise ValueError(f'Unknown training settings: {sorted(unknown)}')
        base.update(group)
    base.update(ema_decay=ema['decay'], lambda_what_max=loss['lambda_what_max'],
                warmup_end_step=warmup['warmup_steps'])
    return base


class TrainingModule(nn.Module):

    def __init__(self, model, stage):
        super().__init__()
        self.model = model
        self.stage = stage

    def forward(self, batch):
        if self.stage == 'stage1':
            return self.model(batch)
        if self.stage == 'distilling':
            validate_distillation_batch(batch)
        return self.model.training_step(**batch)['total_loss']


def lr_factor(step, settings):
    warm = settings['warmup_steps']
    peak = settings['peak_factor']
    if step < warm:
        start = settings['start_factor']
        return start + (peak - start) * step / warm
    horizon = settings.get('schedule_horizon', settings.get('total_steps'))
    progress = min(1., (step - warm) / (horizon - warm))
    if settings['schedule'] == 'cosine':
        progress = 0.5 * (1 - math.cos(math.pi * progress))
    return peak + (settings['end_factor'] - peak) * progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['stage1', 'action_query', 'distilling'], required=True)
    parser.add_argument('--input-factory', default='krug.training.data:loader')
    parser.add_argument('--dataset-path', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--task-conditioning', required=True)
    parser.add_argument('--vae', required=True)
    parser.add_argument('--text-encoder', default=None)
    parser.add_argument('--tokenizer', default=None)
    parser.add_argument('--output', required=True)
    parser.add_argument('--training-settings', required=True)
    parser.add_argument('--max-steps', type=int, required=True)
    parser.add_argument('--gradient-accumulation', type=int, default=1)
    args = parser.parse_args()
    if args.stage == 'stage1' and (not args.text_encoder or not args.tokenizer):
        parser.error('Stage1 requires text encoder weights and tokenizer assets')
    args.settings = training_settings(args.stage, args.training_settings)
    args.batch_size = args.settings['batch_size']
    args.save_every = args.settings['save_every']
    args.learning_rate = args.settings['learning_rate']
    args.backbone_learning_rate = args.settings.get('backbone_learning_rate', args.learning_rate)
    if min(args.batch_size, args.max_steps, args.gradient_accumulation, args.save_every) < 1:
        parser.error('Counts must be positive')
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation, mixed_precision='bf16')
    deepspeed = accelerator.state.deepspeed_plugin
    clip = float(args.settings['gradient_clip_norm'])
    if deepspeed is not None:
        deepspeed.deepspeed_config['gradient_clipping'] = clip
    core = build_model(args, accelerator.device)
    loader = load_inputs(args.input_factory, args.dataset_path, args.batch_size, args.stage)
    groups = {}
    for (name, parameter) in core.named_parameters():
        if not parameter.requires_grad:
            continue
        if args.stage == 'distilling' and deepspeed is None:
            parameter.data = parameter.detach().float()
        lr = args.backbone_learning_rate if args.stage == 'distilling' and 'video_model.wan_model' in name else args.learning_rate
        if args.stage == 'stage1' and 'task_text_projection' in name:
            lr = args.learning_rate * float(args.settings['task_projection_lr_multiplier'])
        groups.setdefault(lr, []).append(parameter)
    optimizer = torch.optim.AdamW(
        [{'params': params, 'lr': lr, 'base_lr': lr} for lr, params in groups.items()],
        weight_decay=float(args.settings['weight_decay']),
        betas=tuple(args.settings['optimizer_betas']),
        foreach=False if args.stage == 'distilling' else None,
    )
    model = TrainingModule(core, args.stage)
    (model, optimizer, loader) = accelerator.prepare(model, optimizer, loader)
    core = accelerator.unwrap_model(model).model
    ema = None
    if args.stage == 'distilling':
        ema = ModelEMA(core, accelerator, args.settings['ema_decay'],
                       engine=model if deepspeed is not None else None)
    optimizer.zero_grad(set_to_none=True)
    step = 0
    epoch = 0
    model.train()
    while step < args.max_steps:
        if hasattr(loader, 'set_epoch'):
            loader.set_epoch(epoch)
        seen = False
        for batch in loader:
            seen = True
            if args.stage == 'distilling':
                core.set_distillation_step(step)
            # W2AD advances its linear scheduler after the first optimizer update.
            if args.stage != 'distilling' or step:
                for group in optimizer.param_groups:
                    group['lr'] = group['base_lr'] * lr_factor(step, args.settings)
            with accelerator.accumulate(model):
                with torch.autocast(device_type=accelerator.device.type, dtype=torch.bfloat16):
                    loss = model(batch)
                accelerator.backward(loss)
                if accelerator.sync_gradients and deepspeed is None:
                    accelerator.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
                continue
            if ema is not None:
                ema.update()
            step += 1
            if step == 1 or step % 50 == 0:
                avg_loss = accelerator.reduce(loss.detach().float(), reduction='mean')
                accelerator.print(f'{args.stage} step={step} loss={avg_loss.item():.5f}')
            if step % args.save_every == 0 or step == args.max_steps:
                accelerator.wait_for_everyone()
                state = ema.state_dict() if ema is not None else None
                if accelerator.is_main_process:
                    output = Path(args.output)
                    output.mkdir(parents=True, exist_ok=True)
                    if args.stage == 'stage1':
                        export_stage1(core, output / f'checkpoint_{step}.safetensors')
                    elif ema is not None:
                        name = 'model.pt' if step == args.max_steps else f'checkpoint_{step}.pt'
                        torch.save(state, output / name)
                    else:
                        torch.save(core.state_dict(), output / f'checkpoint_{step}.pt')
                del state
                accelerator.wait_for_everyone()
            if step >= args.max_steps:
                break
        if not seen:
            raise ValueError('The input factory produced no batches')
        epoch += 1


if __name__ == '__main__':
    main()
