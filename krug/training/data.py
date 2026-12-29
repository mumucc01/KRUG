"""Read synchronized, pre-encoded clips. Each row selects a target modality."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset, DataLoader, Sampler


class Clips(Dataset):
    def __init__(self, path, stage):
        self.root = Path(path).resolve().parent
        with open(path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.stage = stage
        if not self.rows:
            raise ValueError("Empty clip manifest")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["file"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Clip must be inside the manifest directory")
        data = load_file(str(path))
        task = row["modality_id"]
        if type(task) is not int or task not in range(5):
            raise ValueError("Invalid target modality")
        first = data["first_frame"].float()
        future = data["target"].float()
        if future.ndim != 4 or future.shape[1:] != first.shape or first.shape[0] != 3:
            raise ValueError("Expected CHW current RGB and TCHW future target")
        if self.stage == "stage1":
            video = torch.cat([first[None], future])
            return dict(video=video, condition=first, modality_id=task,
                        instruction=row["instruction"],
                        video_valid=data.get("valid", torch.ones(len(video), dtype=torch.bool)))
        if future.shape != (8, 3, 352, 320):
            raise ValueError("Expected eight 352 x 320 future frames")
        batch = dict(first_frame=first, state=data["state"].float(),
                     actions=data["actions"].float(), video_task_ids=task,
                     language_embeddings=data["language_embeddings"], video_frames=future)
        if self.stage == "distilling" and task != 0:
            batch["video_frames"] = data["rgb"].float()
            batch["vlm_inputs"] = dict(teacher_video_frames=future,
                                       video_valid_pixel_mask=data["pixel_mask"].bool())
        return batch


class DistillationSampler(Sampler):
    """Shuffle full RGB-only and paired batches before Accelerate shards them."""

    def __init__(self, rows, batch_size):
        self.batch_size = batch_size
        self.epoch = 0
        groups = ([], [])
        for index, row in enumerate(rows):
            groups[row["modality_id"] != 0].append(index)
        self.groups = [torch.tensor(g, dtype=torch.long) for g in groups if g]

    def __len__(self):
        return sum((len(g) // self.batch_size) * self.batch_size for g in self.groups)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.epoch)
        size = self.batch_size
        batches = []
        for group in self.groups:
            count = len(group) // size * size
            indices = torch.randperm(len(group), generator=rng)[:count]
            batches.append(group[indices].reshape(-1, size))
        batches = torch.cat(batches)
        order = torch.randperm(len(batches), generator=rng)
        return iter(batches[order].flatten().tolist())


def loader(dataset_path, batch_size, stage):
    dataset = Clips(dataset_path, stage)
    sampler = DistillationSampler(dataset.rows, batch_size) if stage == "distilling" else None
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      shuffle=sampler is None, drop_last=sampler is not None, pin_memory=True)
