# -*- coding: utf-8 -*-
"""用官方实现（third_party/gptq_official）在 OPT 上做量化，作为对照基准。

目的：把"实现差异"与"校准数据差异"分开。
用法：
    python scripts/run_official_gptq.py --model D:\\hf_models\\opt-125m --bits 3 \
        --tokens 32768 --group -1
"""
import argparse
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "gptq_official"))

from src.model_utils import load_model, token_windows, perplexity  # noqa: E402
from gptq import GPTQ                                             # noqa: E402
from quant import Quantizer                                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("OPT_125M_PATH", "hf_models/opt-125m"))
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--group", type=int, default=-1)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--damp", type=float, default=0.01)
    a = ap.parse_args()

    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    test = open(os.path.join(ROOT, "data", "wikitext2_test.txt"), encoding="utf-8").read()

    model, tok = load_model(a.model, torch.float16, "cuda")
    calib = token_windows(train, tok, 2048, max_windows=max(1, a.tokens // 2048))
    val = token_windows(test, tok, 2048)

    base_batches = [val[i:i + 1] for i in range(val.shape[0])]
    ppl0, _, _ = perplexity(model, base_batches, "cuda")
    print("[base] FP16 PPL %.4f (%d windows)" % (ppl0, val.shape[0]), flush=True)

    # 为每个 Linear 建一个官方 GPTQ 对象
    gptqs = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in name:
            q = Quantizer()
            q.configure(a.bits, perchannel=True, sym=False, mse=False)
            g = GPTQ(m)
            g.quantizer = q
            gptqs[name] = g

    handles = []

    def make(name):
        def hook(mod, inp, out):
            gptqs[name].add_batch(inp[0].data, out.data)
        return hook

    for name, m in model.named_modules():
        if name in gptqs:
            handles.append(m.register_forward_hook(make(name)))

    with torch.no_grad():
        for i in range(calib.shape[0]):
            model(input_ids=calib[i:i + 1].cuda())
    for h in handles:
        h.remove()
    print("[calib] %d batches x 2048 tokens" % calib.shape[0], flush=True)

    for i, (name, g) in enumerate(gptqs.items()):
        g.fasterquant(blocksize=128, percdamp=a.damp, groupsize=a.group, actorder=False)
        g.free()
        if (i + 1) % 20 == 0:
            print("[quant] %d/%d layers" % (i + 1, len(gptqs)), flush=True)

    ppl1, _, _ = perplexity(model, base_batches, "cuda")
    print("[official] bits=%d group=%d PPL %.4f  (%+.1f%% vs FP16)"
          % (a.bits, a.group, ppl1, 100 * (ppl1 / ppl0 - 1)), flush=True)


if __name__ == "__main__":
    main()
