# -*- coding: utf-8 -*-
"""诊断：真实 OPT 激活上，GPTQ 在**留出激活**上是否仍优于 RTN。

校准集取 WikiText-2 训练段，评测集取测试段（不同文本），
避免"用校准激活自评"造成的过拟合假象。
"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.model_utils import load_model, layer_names, token_windows
from src.gptq_core import gptq_layer
from src.baselines import rtn_layer
from src.metrics import rel_output_error
from src.hessian import build_hessian, condition_number

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OPT_125M_PATH", "hf_models/opt-125m")


@torch.no_grad()
def capture(model, batches, layer_name, device="cuda"):
    store = []
    target = dict(layer_names(model))[layer_name]

    def hook(mod, inp, out):
        x = inp[0].detach()
        store.append(x.reshape(-1, x.shape[-1]))

    h = target.register_forward_hook(hook)
    for b in batches:
        model(input_ids=b.to(device))
    h.remove()
    return torch.cat(store, 0).T.contiguous().cpu().numpy().astype(np.float64)


def main():
    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    test = open(os.path.join(ROOT, "data", "wikitext2_test.txt"), encoding="utf-8").read()
    model, tok = load_model(MODEL, torch.float16, "cuda")

    cal = token_windows(train, tok, 2048, max_windows=4)     # 8192 token
    val = token_windows(test, tok, 2048, max_windows=4)      # 8192 token（不同文本）

    names = [n for n, m in layer_names(model) if n.endswith(("fc1", "q_proj", "out_proj"))]
    picks = names[:6]
    print("层：", picks)

    for name in picks:
        Xc = capture(model, [cal[i:i + 1] for i in range(cal.shape[0])], name)
        Xe = capture(model, [val[i:i + 1] for i in range(val.shape[0])], name)
        W = dict(model.named_modules())[name].weight.detach().float().cpu().numpy().astype(np.float64)
        Hc = build_hessian(Xc)
        line = []
        for bits in (4, 3):
            r = rel_output_error(W, rtn_layer(W, bits, 128), Xe)
            g = rel_output_error(W, gptq_layer(W, X=Xc, bits=bits, group_size=128, damp=0.01), Xe)
            line.append("%db RTN %.4f GPTQ %.4f (%+.0f%%)" % (bits, r, g, 100 * (g / r - 1)))
        print("%-38s cond=%8.1f | %s" % (name, condition_number(Hc), " | ".join(line)))


if __name__ == "__main__":
    main()
