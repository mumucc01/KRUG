"""Moving average over optimizer master weights for the RGB policy."""
import torch


class ModelEMA:
    def __init__(self, model, accelerator, decay, engine=None):
        self.model = model
        self.accelerator = accelerator
        self.decay = float(decay)
        if not 0 <= self.decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = None
        if engine is None:
            self.params = params if accelerator.is_main_process else []
        else:
            opt = engine.optimizer
            if int(engine.zero_optimization_stage()) != 1 or getattr(opt, "round_robin_gradients", False):
                raise ValueError("EMA requires ZeRO-1 with consecutive partitions")
            self.optimizer = opt
            self.groups = opt.bit16_groups
            expected = {id(p) for p in params}
            for group, shard in zip(self.groups, self._masters(), strict=True):
                for p in group:
                    expected.remove(id(p))
                if shard.ndim != 1 or sum(p.numel() for p in group) > shard.numel() * accelerator.num_processes:
                    raise ValueError("Invalid ZeRO partition shape")
            if expected:
                raise ValueError("Trainable parameters missing from optimizer")
        if any(x.dtype != torch.float32 for x in self._masters()):
            raise ValueError("EMA requires FP32 master weights")
        self.shadow = [x.detach().clone() for x in self._masters()]

    def _masters(self):
        return self.params if self.optimizer is None else self.optimizer.single_partition_of_fp32_groups

    @torch.no_grad()
    def update(self):
        for avg, master in zip(self.shadow, self._masters(), strict=True):
            avg.mul_(self.decay).add_(master, alpha=1.0 - self.decay)

    def _gather_group(self, shard):
        world = self.accelerator.num_processes
        result = None
        if self.accelerator.is_main_process:
            result = torch.empty((world, shard.numel()), device="cpu", dtype=torch.bfloat16)
        offset = 0
        for part in shard.split(max(1, (8 * 1024 ** 2) // world)):
            gathered = self.accelerator.gather(part.contiguous()).reshape(world, -1)
            if result is not None:
                result[:, offset:offset + part.numel()].copy_(gathered)
            offset += part.numel()
        return result

    @torch.no_grad()
    def state_dict(self):
        """Collect on all ranks and return a shared-storage BF16 policy on rank zero."""
        if self.optimizer is None:
            values = {id(p): avg.to(device="cpu", dtype=torch.bfloat16)
                      for p, avg in zip(self.params, self.shadow, strict=True)}
        else:
            values = {}
            for group, shard in zip(self.groups, self.shadow, strict=True):
                merged = self._gather_group(shard)
                if merged is not None:
                    offset = 0
                    for p in group:
                        piece = merged.view(-1).narrow(0, offset, p.numel())
                        values[id(p)] = piece.view_as(p).clone()
                        offset += p.numel()
                    del merged, piece
        if not self.accelerator.is_main_process:
            return None
        state = {}
        for name, tensor in self.model.state_dict(keep_vars=True).items():
            if id(tensor) not in values:
                if tensor.requires_grad:
                    raise ValueError(f"Missing EMA weight for {name}")
                dtype = torch.bfloat16 if tensor.is_floating_point() else tensor.dtype
                values[id(tensor)] = tensor.detach().to(device="cpu", dtype=dtype)
            state[name] = values[id(tensor)]
        return state
