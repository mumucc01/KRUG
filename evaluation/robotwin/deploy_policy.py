"""RoboTwin 2.0 policy adapter for the distilled RGB policy."""
import os
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from krug.models.encoders import read_weights
from krug.models.text_encoder import HuggingfaceTokenizer, WanTextEncoder
from krug.training.build import build_model
from krug.policy import policy_config


def rgb_canvas(observation):
    cameras = observation["observation"]
    head, left, right = [
        np.asarray(cameras[name]["rgb"])
        for name in ("head_camera", "left_camera", "right_camera")
    ]
    if any(x.shape != (240, 320, 3) for x in (head, left, right)):
        raise ValueError("Each camera must supply a 240 x 320 RGB image")
    wrists = [cv2.resize(x, (160, 120))[2:] for x in (left, right)]
    canvas = np.vstack((head[6:], np.hstack(wrists)))
    frame = torch.from_numpy(canvas).permute(2, 0, 1).float()
    if canvas.dtype == np.uint8 or frame.max() > 1:
        frame /= 255.
    return frame.unsqueeze(0)


class Policy:
    def __init__(self, checkpoint):
        self.device = torch.device("cuda")
        config = policy_config(checkpoint, os.environ.get("MODEL_CONFIG"))
        self.inference = config["inference"]
        args = SimpleNamespace(
            stage="inference", checkpoint=checkpoint, batch_size=1,
            vae=os.environ["VAE"], settings=config,
        )
        self.policy = build_model(args, self.device)
        self.tokenizer = HuggingfaceTokenizer(os.environ["TOKENIZER"], seq_len=512, clean="whitespace")
        self.encoder = WanTextEncoder()
        self.encoder.load_state_dict(read_weights(os.environ["T5"]), strict=True)
        self.encoder.eval().requires_grad_(False).to(self.device, dtype=torch.bfloat16)
        self.steps = int(os.environ.get("DENOISE_STEPS", self.inference["num_inference_timesteps"]))
        self.reset()

    def reset(self):
        self.prompt = None
        self.context = None

    @torch.inference_mode()
    def predict(self, observation, instruction):
        prompt = os.environ.get("PROMPT_PREFIX", self.inference["prompt_prefix"]) + instruction
        if prompt != self.prompt:
            ids, mask = self.tokenizer([prompt], return_mask=True, add_special_tokens=True)
            hidden = self.encoder(ids.to(self.device), mask.to(self.device))
            self.context = [hidden[0, :int(mask.sum())]]
            self.prompt = prompt
        state = torch.as_tensor(observation["joint_action"]["vector"], device=self.device,
                                dtype=torch.float32).reshape(1, 14)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, chunk = self.policy.inference_step(
                first_frame=rgb_canvas(observation).to(self.device),
                state=state, language_embeddings=self.context,
                video_task_ids=torch.full((1,), self.inference["task_id"], dtype=torch.long, device=self.device),
                video_schedule_shift=self.inference["video_shift"],
                action_schedule_shift=self.inference["action_shift"],
                num_inference_steps=self.steps, decode_video=False,
            )
        if chunk.shape != (1, 16, 14) or not torch.isfinite(chunk).all():
            raise ValueError("Invalid predicted qpos chunk")
        return chunk[0].cpu().numpy()


def get_model(usr_args):
    # RoboTwin uses ckpt_setting as a directory label.
    return Policy(os.environ.get("KRUG_POLICY") or usr_args["ckpt_setting"])


def eval(TASK_ENV, model, observation):
    for qpos in model.predict(observation, TASK_ENV.get_instruction()):
        TASK_ENV.take_action(qpos, action_type="qpos")


def reset_model(model):
    model.reset()
