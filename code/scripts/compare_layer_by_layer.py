# -*- coding: utf-8 -*-
"""逐层对拍：同一份 X、同一配置下，比较本项目与官方实现的量化结果。"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "gptq_official"))

from src.model_utils import load_model, token_windows        # noqa: E402
from src.gptq_core import gptq_layer                          # noqa: E402
from gptq import GPTQ                                         # noqa: E402
from quant import Quantizer                                   # noqa: E402

MODEL = os.environ.get("OPT_125M_PATH", "hf_models/opt-125m")
BITS = 3
TOKENS = 16384


@torch.no_grad()
def main():
    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    model, tok = load_model(MODEL, torch.float16, "cuda")
    calib = token_windows(train, tok, 2048, max_windows=TOKENS // 2048)

    names = ["model.decoder.layers.0.fc1", "model.decoder.layers.0.fc2",
             "model.decoder.layers.0.self_attn.out_proj", "model.decoder.layers.1.fc1"]
    mods = dict(model.named_modules())
    store = {n: [] for n in names}
    handles = []

    def make(n):
        def hook(m, inp, out):
            store[n].append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
        return hook

    for n in names:
        handles.append(mods[n].register_forward_hook(make(n)))
    for i in range(calib.shape[0]):
        model(input_ids=calib[i:i + 1].cuda())
    for h in handles:
        h.remove()

    for n in names:
        X = torch.cat(store[n], 0).T.contiguous()           # (d_in, tokens)
        m = mods[n]
        W = m.weight.detach().float().cpu().numpy().astype(np.float64)

        ours = gptq_layer(W, X=X.cpu().numpy().astype(np.float64), bits=BITS,
                          group_size=-1, blocksize=128, damp=0.01)

        q = Quantizer()
        q.configure(BITS, perchannel=True, sym=False, mse=False)
        g = GPTQ(m)
        g.quantizer = q
        g.add_batch(X.T.contiguous().to("cuda"), None)   # add_batch 期望 (tokens, d_in)
        g.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False)
        off = m.weight.detach().float().cpu().numpy().astype(np.float64)

        H = 2.0 * (X.cpu().numpy().astype(np.float64) @ X.cpu().numpy().astype(np.float64).T)
        y = W @ X.cpu().numpy().astype(np.float64)
        e_ours = np.linalg.norm(y - ours @ X.cpu().numpy().astype(np.float64)) / np.linalg.norm(y)
        e_off = np.linalg.norm(y - off @ X.cpu().numpy().astype(np.float64)) / np.linalg.norm(y)
        print("%-42s d_in=%4d  diff=%.4f  ours=%.4f  official=%.4f"
              % (n.replace("model.decoder.layers.", "L"), W.shape[1],
                 np.max(np.abs(ours - off)), e_ours, e_off), flush=True)

        # 恢复原权重，避免影响后续层的激活
        m.weight.data.copy_(torch.from_numpy(W).to(m.weight.dtype))


if __name__ == "__main__":
    main()
