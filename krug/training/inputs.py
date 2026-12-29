import importlib
import torch


def load_inputs(factory, dataset_path, batch_size, stage):
    if '<' in factory or '<' in dataset_path:
        raise ValueError('Replace <DATA_MODULE:FACTORY> and <DATASET_PATH>')
    (module, name) = factory.split(':', 1)
    create = getattr(importlib.import_module(module), name)
    loader = create(dataset_path=dataset_path, batch_size=batch_size, stage=stage)
    if not isinstance(loader, torch.utils.data.DataLoader):
        raise TypeError('The input factory must return a torch DataLoader of prepared model batches')
    return loader


def validate_distillation_batch(batch):
    ids = batch.get('video_task_ids')
    frames = batch.get('video_frames')
    if not isinstance(frames, torch.Tensor) or frames.ndim != 5:
        raise ValueError('video_frames must have shape [B,T,C,H,W]')
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.shape != (frames.shape[0],):
        raise ValueError('Exactly one integer task ID is required per sample')
    inputs = batch.get('vlm_inputs')
    if not inputs:
        if bool((ids != 0).any()):
            raise ValueError('RGB-only batches require task ID 0')
        return batch
    if bool(((ids < 1) | (ids > 4)).any()):
        raise ValueError('Paired batches require auxiliary task IDs in [1,4]')
    for key in ('teacher_video_frames', 'video_valid_pixel_mask'):
        if not isinstance(inputs.get(key), torch.Tensor):
            raise ValueError(f'Paired samples require {key}')
    if inputs['teacher_video_frames'].shape != frames.shape:
        raise ValueError('Teacher and student video shapes must match')
    mask = inputs['video_valid_pixel_mask']
    if not isinstance(mask, torch.Tensor) or mask.shape != (
            frames.shape[0], frames.shape[-2], frames.shape[-1]):
        raise ValueError('video_valid_pixel_mask must have shape [B,H,W]')
    return batch
