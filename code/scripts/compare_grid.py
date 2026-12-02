# -*- coding: utf-8 -*-
"""对比本项目与官方的逐行量化网格（scale / zero）。"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "gptq_official"))

from src.model_utils import load_model                          # noqa: E402
from src.quantizer import make_grid                             # noqa: E402
from quant import Quantizer                                     # noqa: E402


@torch.no_grad()
def main():
    model, _ = load_model(os.environ.get("OPT_125M_PATH", "hf_models/opt-125m"), torch.float16, "cuda")
    for name in ["model.decoder.layers.0.fc1", "model.decoder.layers.0.fc2"]:
        m = dict(model.named_modules())[name]
        W32 = m.weight.detach().float()
        W64 = W32.cpu().numpy().astype(np.float64)

        for bits in (4, 3):
            sc, zr, _ = make_grid(W64, bits, -1)
            q = Quantizer(); q.configure(bits, perchannel=True, sym=False, mse=False)
            q.find_params(W32, weight=True)
            sc_o = q.scale.flatten().cpu().numpy().astype(np.float64)
            zr_o = q.zero.flatten().cpu().numpy().astype(np.float64)

            d_scale = np.abs(sc[:, 0] - sc_o)
            d_zero = np.abs(zr[:, 0] - zr_o)
            print("%-34s %db  scale: max|Δ|=%.2e (相对 %.1e)  zero: max|Δ|=%.3f  zero 不同的行 %d/%d"
                  % (name.split(".")[-1], bits, d_scale.max(), d_scale.max() / sc_o.mean(),
                     d_zero.max(), int((d_zero > 1e-9).sum()), len(zr_o)))


if __name__ == "__main__":
    main()
