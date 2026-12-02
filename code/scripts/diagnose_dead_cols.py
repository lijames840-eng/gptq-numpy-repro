# -*- coding: utf-8 -*-
"""诊断：本项目与官方量化结果的差异落在哪些列上（死列 vs 活跃列）。"""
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
from src.hessian import build_hessian                     # noqa: E402
from gptq import GPTQ                                     # noqa: E402
from quant import Quantizer                               # noqa: E402

MODEL = os.environ.get("OPT_125M_PATH", "hf_models/opt-125m")
BITS = 3


@torch.no_grad()
def main():
    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    model, tok = load_model(MODEL, torch.float16, "cuda")
    calib = token_windows(train, tok, 2048, max_windows=8)

    names = ["model.decoder.layers.0.fc1", "model.decoder.layers.0.fc2"]
    mods = dict(model.named_modules())
    store = {n: [] for n in names}
    hs = []
    for n in names:
        def make(nm):
            def hook(m, inp, out):
                store[nm].append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
            return hook
        hs.append(mods[n].register_forward_hook(make(n)))
    for i in range(calib.shape[0]):
        model(input_ids=calib[i:i + 1].cuda())
    for h in hs:
        h.remove()

    for n in names:
        X = torch.cat(store[n], 0).T.contiguous()              # (d_in, tokens)
        Xn = X.cpu().numpy().astype(np.float64)
        m = mods[n]
        W = m.weight.detach().float().cpu().numpy().astype(np.float64)

        H = build_hessian(Xn)
        dead = np.diag(H) == 0

        ours = gptq_layer(W, X=Xn, bits=BITS, group_size=-1, blocksize=128, damp=0.01)

        q = Quantizer(); q.configure(BITS, perchannel=True, sym=False, mse=False)
        g = GPTQ(m); g.quantizer = q
        g.add_batch(X.T.contiguous().to("cuda"), None)
        g.fasterquant(blocksize=128, percdamp=0.01, groupsize=-1, actorder=False)
        off = m.weight.detach().float().cpu().numpy().astype(np.float64)

        d = np.abs(ours - off)
        mask = d > 1e-6
        print("%s d_in=%d dead_cols=%d" % (n, W.shape[1], dead.sum()))
        print("   differing entries: %d (%.2f%%)" % (mask.sum(), 100 * mask.mean()))
        if dead.any():
            print("   死列内部差异占比: %.1f%% / 活跃列: %.1f%%"
                  % (100 * mask[:, dead].mean(), 100 * mask[:, ~dead].mean()))
            print("   官方死列是否全为 0: %s" % bool(np.all(off[:, dead] == 0)))
            print("   我方死列是否全为 0: %s" % bool(np.all(ours[:, dead] == 0)))
        print("   max|ΔW| 死列 %.4f / 活跃列 %.4f"
              % (d[:, dead].max() if dead.any() else 0, d[:, ~dead].max()))
        m.weight.data.copy_(torch.from_numpy(W).to(m.weight.dtype))


if __name__ == "__main__":
    main()
