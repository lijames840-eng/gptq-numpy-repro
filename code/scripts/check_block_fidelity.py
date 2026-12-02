# -*- coding: utf-8 -*-
"""校验：用缓存输入逐 block 复算，是否与模型真实前向完全一致（逐 block 对比）。"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.model_utils import load_model, token_windows          # noqa: E402
from run_opt import capture_block_mask, run_block_stream       # noqa: E402


@torch.no_grad()
def main():
    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    model, tok = load_model(os.environ.get("OPT_125M_PATH", "hf_models/opt-125m"), torch.float16, "cuda")
    calib = token_windows(train, tok, 2048, max_windows=2)

    blocks = model.model.decoder.layers
    inputs = {}
    hs = []
    for i, blk in enumerate(blocks):
        def make(i):
            def hook(m, inp, out):
                inputs.setdefault(i, []).append(inp[0].detach().to("cpu"))
            return hook
        hs.append(blk.register_forward_hook(make(i)))
    for j in range(calib.shape[0]):
        model(input_ids=calib[j:j + 1].cuda())
    for h in hs:
        h.remove()
    streams = [torch.cat(inputs[i], 0) for i in range(len(blocks))]

    mask = capture_block_mask(model, [calib[0:1]], "cuda")
    dev, dt = next(model.parameters()).device, next(model.parameters()).dtype

    for bi in range(min(4, len(blocks))):
        out = run_block_stream(blocks[bi], streams[bi].to(device=dev, dtype=dt), mask=mask)
        diff = (out.cpu().float() - streams[bi + 1].float()).abs().max().item()
        scale = streams[bi + 1].abs().max().item()
        print("block %d: max|diff| = %.3e   (max|ref| = %.1f, 相对 %.1e)"
              % (bi, diff, scale, diff / scale), flush=True)


if __name__ == "__main__":
    main()
