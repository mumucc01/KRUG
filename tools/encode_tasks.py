"""Create a reference conditioning table using frozen, mask-pooled UMT5 features."""
import argparse

import torch
from safetensors.torch import save_file

from krug.models.encoders import read_weights
from krug.models.text_encoder import HuggingfaceTokenizer, WanTextEncoder

PROMPTS = [
    "Generate a rgb video.",
    "Generate a depth video.",
    "Generate a surface normal video.",
    "Generate a semantic segmentation video.",
    "Generate a optical flow video.",
]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-encoder", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tokenizer = HuggingfaceTokenizer(args.tokenizer, seq_len=512, clean="whitespace")
    encoder = WanTextEncoder()
    encoder.load_state_dict(read_weights(args.text_encoder), strict=True)
    encoder.eval().to("cuda", dtype=torch.bfloat16)
    ids, mask = tokenizer(PROMPTS, return_mask=True, add_special_tokens=True)
    mask = mask.cuda()
    features = encoder(ids.cuda(), mask).float()
    pooled = (features * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    save_file({"task_text_features": pooled.cpu().contiguous()}, args.output)


if __name__ == "__main__":
    main()
