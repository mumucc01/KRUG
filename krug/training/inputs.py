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


def require_multimodal(batch):
    inputs = batch.get('vlm_inputs')
    if not isinstance(inputs, dict):
        raise ValueError('Multimodal distillation requires paired teacher inputs')
    for key in ('teacher_video_frames', 'video_valid_pixel_mask'):
        if inputs.get(key) is None:
            raise ValueError(f'Multimodal distillation requires {key}')
    ids = batch.get('video_task_ids')
    if not isinstance(ids, torch.Tensor) or ids.numel() == 0:
        raise ValueError('Multimodal distillation requires auxiliary task IDs')
    if ids.dtype != torch.long or bool(((ids < 1) | (ids > 4)).any()):
        raise ValueError('Auxiliary task IDs must be integers in [1,4]')
    frames = batch.get('video_frames')
    if not isinstance(frames, torch.Tensor) or frames.ndim != 5:
        raise ValueError('video_frames must have shape [B,T,C,H,W]')
    if tuple(inputs['teacher_video_frames'].shape) != tuple(frames.shape):
        raise ValueError('Teacher and student video shapes must match')
    if ids.shape != (frames.shape[0],):
        raise ValueError('Exactly one auxiliary task ID is required per sample')
    mask = inputs['video_valid_pixel_mask']
    if not isinstance(mask, torch.Tensor) or mask.shape != (
            frames.shape[0], frames.shape[-2], frames.shape[-1]):
        raise ValueError('video_valid_pixel_mask must have shape [B,H,W]')
    return batch
