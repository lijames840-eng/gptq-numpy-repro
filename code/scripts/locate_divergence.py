# -*- coding: utf-8 -*-
"""定位分歧起点：逐列比较本项目与官方量化结果，看差异从第几列开始、是否随列累积。"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "gptq_official"))

from src.model_utils import load_model, token_windows    # noqa: E402
from src.gptq_core import gptq_layer                      # noqa: E402
from gptq import GPTQ                                     # noqa: E402
from quant import Quantizer                               # noqa: E402


@torch.no_grad()
def main():
    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    model, tok = load_model(os.environ.get("OPT_125M_PATH", "hf_models/opt-125m"), torch.float16, "cuda")
    calib = token_windows(train, tok, 2048, max_windows=4)
    name = "model.decoder.layers.0.fc1"
    m = dict(model.named_modules())[name]

    store = []

    def hook(mod, inp, out):
        store.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))

    h = m.register_forward_hook(hook)
    for i in range(calib.shape[0]):
        model(input_ids=calib[i:i + 1].cuda())
    h.remove()
    X = torch.cat(store, 0).T.contiguous()
    Xn = X.cpu().numpy().astype(np.float64)
    W = m.weight.detach().float().cpu().numpy().astype(np.float64)

    for bits in (4, 3):
        ours = gptq_layer(W, X=Xn, bits=bits, group_size=-1, blocksize=128, damp=0.01)
        q = Quantizer(); q.configure(bits, perchannel=True, sym=False, mse=False)
        g = GPTQ(m); g.quantizer = q
        g.add_batch(X.T.contiguous().to("cuda"), None)
        g.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False)
        off = m.weight.detach().float().cpu().numpy().astype(np.float64)
        m.weight.data.copy_(torch.from_numpy(W).to(m.weight.dtype))

        d = np.abs(ours - off)
        colmax = d.max(axis=0)
        print("%d-bit: 第 0 列 max|Δ|=%.3e；前 5 列 %s" % (
            bits, colmax[0], np.array2string(colmax[:5], precision=2)))
        print("        第 100 列 %.2e；第 400 列 %.2e；第 700 列 %.2e；差异>1e-6 的列数 %d/%d"
              % (colmax[100], colmax[400], colmax[700], int((colmax > 1e-6).sum()), len(colmax)))


if __name__ == "__main__":
    main()
