# -*- coding: utf-8 -*-
"""模型加载、校准激活采集、困惑度评测的公共函数。"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch


def load_model(path, dtype=torch.float32, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    model.eval().to(device)
    return model, tok


def token_windows(text, tok, seq=2048, max_windows=None):
    """整篇文本 → 不重叠的 seq 长度 token 窗口（与论文评测口径一致）。"""
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = ids.numel() // seq
    if max_windows:
        n = min(n, max_windows)
    return ids[: n * seq].view(n, seq)


@torch.no_grad()
def perplexity(model, batches, device="cuda"):
    """返回 (ppl, n_tokens, seconds)。"""
    t0 = time.time()
    total_nll, total_tok = 0.0, 0
    for b in batches:
        b = b.to(device)
        out = model(input_ids=b, labels=b)
        # HF 的 loss 是 mean over seq-1 个预测位置
        n_pred = b.shape[1] - 1
        total_nll += float(out.loss) * n_pred
        total_tok += n_pred
    dt = time.time() - t0
    return float(np.exp(total_nll / total_tok)), total_tok, dt


def layer_names(model):
    """返回 [(名字, 模块)]，只保留 Linear（排除 lm_head）。"""
    import torch.nn as nn
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            out.append((name, mod))
    return out


def collect_inputs(model, batches, device="cuda", max_tokens=None):
    """一次前向采集所有 Linear 层的输入激活，返回 {层名: X (d_in, m)}。

    注意内存：m = 样本数 × 序列长度；OPT-1.3B 建议 max_tokens ≤ 16384。
    """
    store = {name: [] for name, _ in layer_names(model)}
    handles = []

    def make_hook(nm):
        def hook(mod, inp, out):
            x = inp[0].detach()
            store[nm].append(x.reshape(-1, x.shape[-1]))
        return hook

    for name, mod in layer_names(model):
        handles.append(mod.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        for b in batches:
            model(input_ids=b.to(device))

    for h in handles:
        h.remove()

    out = {}
    for name, chunks in store.items():
        X = torch.cat(chunks, dim=0)
        if max_tokens:
            X = X[:max_tokens]
        out[name] = X.T.contiguous().cpu().numpy().astype(np.float64)
    return out
