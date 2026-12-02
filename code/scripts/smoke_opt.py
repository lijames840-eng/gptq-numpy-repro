# -*- coding: utf-8 -*-
"""OPT 真实模型冒烟测试：下载 → 加载 → 抓取层输入 → 单层 GPTQ → 误差与耗时。

只验证机制是否打通，不产出实验结论。
"""
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.hessian import build_hessian, damp_hessian, condition_number
from src.gptq_core import gptq_layer
from src.metrics import rel_output_error

CACHE = os.environ.get("HF_MODELS_DIR", "hf_models")
NAME = "facebook/opt-125m"


def main():
    t0 = time.time()
    path = snapshot_download(NAME, local_dir=os.path.join(CACHE, "opt-125m"),
                             allow_patterns=["*.json", "*.txt", "*.bin", "*.safetensors", "*.model"])
    print("[download] %.1f s -> %s" % (time.time() - t0, path))

    tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    model.eval()
    n_par = sum(p.numel() for p in model.parameters())
    print("[load] params = %.1f M" % (n_par / 1e6))

    # 采集某一层的输入：用重复文本构造 128 条 256-token 校准序列（仅验证机制）
    text = ("The quick brown fox jumps over the lazy dog. Quantization reduces the number of bits "
            "required to store neural network weights while trying to preserve the output. ")
    ids = tok(text * 400, return_tensors="pt").input_ids[0]
    seq = 256
    n_cal = 32
    chunks = ids[: seq * n_cal].view(n_cal, seq)
    print("[calib] tokens = %d, seq = %d, samples = %d" % (ids.numel(), seq, n_cal))

    layer = model.model.decoder.layers[0].fc1
    buf = []

    def hook(mod, inp, out):
        buf.append(inp[0].detach())

    h = layer.register_forward_hook(hook)
    with torch.no_grad():
        t1 = time.time()
        model(chunks)
        t_fwd = time.time() - t1
    h.remove()

    X = torch.cat(buf, dim=0).reshape(-1, layer.in_features).T.numpy().astype(np.float64)
    W = layer.weight.detach().numpy().astype(np.float64)
    print("[capture] X %s  W %s  forward %.2f s" % (X.shape, W.shape, t_fwd))

    H = build_hessian(X)
    Hd, lam, _ = damp_hessian(H)
    print("[hessian] lam=%.4g cond=%.3e" % (lam, condition_number(Hd)))

    t2 = time.time()
    Wq = gptq_layer(W, H=H, bits=4, group_size=128)
    t_q = time.time() - t2
    err = rel_output_error(W, Wq, X)
    print("[gptq] %.1f s  bits=4 g=128  rel_out_err=%.4f" % (t_q, err))

    from src.baselines import rtn_layer
    err_rtn = rel_output_error(W, rtn_layer(W, 4, 128), X)
    print("[rtn ] rel_out_err=%.4f" % err_rtn)
    print("[verdict] %s" % ("GPTQ 优于 RTN" if err < err_rtn else "!! GPTQ 未优于 RTN"))


if __name__ == "__main__":
    main()
