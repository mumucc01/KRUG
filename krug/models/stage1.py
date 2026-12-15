import torch
from torch import nn
from einops import rearrange
from krug.models.video_backbone import WanModel
from krug.models.video_schedule import FlowMatchScheduler
from krug.models.video_loss import FlowMatchSFTLoss
from krug.models.video_time import _separated_timestep_embedding
from krug.utils.gradient import gradient_checkpoint_forward


def video_velocity(dit, latents, timestep, context, generation_task_id, **kwargs):
    t = _separated_timestep_embedding(dit, latents, timestep)
    t = dit.add_task_conditioning_to_time(t, generation_task_id)
    t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    context = dit.text_embedding(context)
    x = dit.patchify(latents)
    (f, h, w) = x.shape[2:]
    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
    freqs = torch.cat([dit.freqs[0][:f].view(f, 1, 1, -
                                             1).expand(f, h, w, -
                                                       1), dit.freqs[1][:h].view(1, h, 1, -
                                                                                 1).expand(f, h, w, -
                                                                                           1), dit.freqs[2][:w].view(1, 1, w, -
                                                                            1).expand(f, h, w, -
                                                                            1)], dim=-
                      1).reshape(f *
                                 h *
                                 w, 1, -
                                 1).to(x.device)
    for block in dit.blocks:
        x = gradient_checkpoint_forward(block, dit.training, False, x, context, t_mod, freqs)
    return dit.unpatchify(dit.head(x, t), (f, h, w))


class Stage1Model(nn.Module):

    def __init__(self, task_text_features, backbone_config=None, encoders=None, schedule_shift=None):
        super().__init__()
        architecture = dict(
            dim=3072,
            in_dim=48,
            ffn_dim=14336,
            out_dim=48,
            text_dim=4096,
            freq_dim=256,
            eps=1e-06,
            patch_size=(
                1,
                2,
                2),
            num_heads=24,
            num_layers=30,
            has_image_input=False,
            seperated_timestep=True,
            require_vae_embedding=False,
            require_clip_embedding=False,
            fuse_vae_embedding_in_latents=True)
        if backbone_config is not None:
            architecture.update(backbone_config)
        self.dit = WanModel(**architecture)
        self.dit.enable_task_text_conditioning(task_text_features)
        self.scheduler = FlowMatchScheduler()
        if schedule_shift is None:
            raise ValueError('Supply the video training schedule shift')
        self.scheduler.set_timesteps(1000, training=True, shift=float(schedule_shift))
        self.encoders = encoders
        self.in_iteration_models = ('dit',)
        self.model_fn = video_velocity

    @property
    def device(self):
        return next(self.dit.parameters()).device

    @property
    def torch_dtype(self):
        return next(self.dit.parameters()).dtype

    def forward(self, batch):
        if 'input_latents' not in batch:
            if self.encoders is None:
                raise ValueError('Input encoders are required for pixel inputs')
            batch = self.encoders(batch, self.device, self.torch_dtype)
        required = (
            'input_latents',
            'first_frame_latents',
            'context',
            'generation_task_id',
            'target_latent_valid_mask')
        for key in required:
            if key not in batch:
                raise ValueError(f'Missing model input: {key}')
        return FlowMatchSFTLoss(self, **batch)
