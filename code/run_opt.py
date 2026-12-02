# -*- coding: utf-8 -*-
"""E5：OPT 全模型逐 block 量化 + WikiText-2 困惑度。

流程（与论文一致）
1. 校准文本切 2048-token 窗口，逐样本前向，按 block 缓存输入；
2. 对每个 decoder block：用该 block 的输入跑一次，钩子采集每个 Linear 的输入激活，
   用 GPTQ 量化其权重并原地替换；再用量化后的 block 前向，把输出作为下一 block 的输入；
3. 全部 block 量化完成后，在测试集上算困惑度。

这样避免一次性缓存所有层激活（OPT-1.3B 约 20 GB），也复现了"用部分量化模型的真实输入"
这一设定。RTN 基线不需要校准，直接按网格量化。
"""
import argparse
import csv
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.model_utils import load_model, token_windows, perplexity
from src.gptq_core import gptq_layer
from src.quantizer import uniform_quantize

RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


def calibrate_batches(tok, text, n_tok, seq=2048):
    wins = token_windows(text, tok, seq, max_windows=max(1, n_tok // seq))
    return [wins[i:i + 1] for i in range(wins.shape[0])]


@torch.no_grad()
def run_block(block, x, mask=None, pos=None):
    kw = {}
    if mask is not None:
        if mask.shape[0] != x.shape[0]:
            mask = mask.expand(x.shape[0], *mask.shape[1:])
        kw["attention_mask"] = mask
    if pos is not None:
        kw["position_ids"] = pos
    return block(x, **kw)[0]


@torch.no_grad()
def capture_block_mask(model, calib, device):
    """从一次完整前向中取出 decoder block 实际收到的 attention_mask（因果掩码）。"""
    box = {}

    def hook(mod, args, kwargs):
        if "attention_mask" in kwargs:
            box["mask"] = kwargs["attention_mask"]

    h = model.model.decoder.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    model(input_ids=calib[0].to(device))
    h.remove()
    return box.get("mask")


@torch.no_grad()
def run_block_stream(block, stream, mask=None):
    """逐样本跑 block（batch=1），避免 fp16 批量 GEMM 带来的数值差异。"""
    outs = []
    for i in range(stream.shape[0]):
        if mask is None:
            m = None
        elif mask.shape[0] == 1:
            m = mask
        else:
            m = mask[i:i + 1]
        outs.append(run_block(block, stream[i:i + 1], mask=m))
    return torch.cat(outs, 0)


@torch.no_grad()
def quantize_model(model, calib, bits, group_size, damp=0.01, verbose=True, act_order=False,
                   backend="ours", sequential=True, work_dtype=np.float64, x_noise=0.0):
    """返回 (耗时秒, 每层误差列表)。"""
    blocks = model.model.decoder.layers
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    mask = capture_block_mask(model, calib, device)

    # 0) 自检：手工跑一个 block，输出应与缓存的下一个 block 输入一致
    # 1) 缓存每个 block 的输入（fp16 存 CPU）
    inputs = {}
    handles = []
    for i, blk in enumerate(blocks):
        def make(i):
            def hook(mod, inp, out):
                inputs.setdefault(i, []).append(inp[0].detach().to("cpu"))
            return hook
        handles.append(blk.register_forward_hook(make(i)))
    for b in calib:
        model(input_ids=b.to(device))
    for h in handles:
        h.remove()
    streams = [torch.cat(inputs[i], 0) for i in range(len(blocks))]

    # 自检：手工复算第 0 个 block，输出应与缓存的下一个 block 输入一致
    if len(streams) > 1:
        chk = run_block_stream(blocks[0], streams[0].to(device=device, dtype=dtype), mask=mask)
        diff = (chk.detach().cpu().float() - streams[1].float()).abs().max().item()
        print("    [check] block0 recompute vs cached input, max abs diff = %.2e" % diff, flush=True)

    # 2) 逐 block 量化
    t0 = time.time()
    layer_errs = []
    for bi, blk in enumerate(blocks):
        x = streams[bi].to(device=device, dtype=dtype)
        captured = {}
        hs = []

        def make_cap(name):
            def hook(mod, inp, out):
                captured[name] = inp[0].detach().reshape(-1, inp[0].shape[-1])
            return hook

        linears = [(n, m) for n, m in blk.named_modules() if isinstance(m, nn.Linear)]
        for n, m in linears:
            hs.append(m.register_forward_hook(make_cap(n)))
        run_block_stream(blk, x, mask=mask)
        for h in hs:
            h.remove()

        for n, m in linears:
            X = captured[n].T.contiguous().float().cpu().numpy().astype(np.float64)
            if x_noise:
                X = X * (1.0 + x_noise * np.random.default_rng(hash(n) % 2**32).standard_normal(X.shape))
            W = m.weight.detach().float().cpu().numpy().astype(np.float64)
            if backend == "official":
                import sys as _sys, os as _os
                _sys.path.insert(0, _os.path.join(ROOT, "third_party", "gptq_official"))
                from gptq import GPTQ as _GPTQ
                from quant import Quantizer as _Q
                qz = _Q(); qz.configure(bits, perchannel=True, sym=False, mse=False)
                gq = _GPTQ(m); gq.quantizer = qz
                gq.add_batch(torch.from_numpy(X.T).float().to(device), None)
                gq.fasterquant(blocksize=128, percdamp=damp, groupsize=group_size, actorder=act_order)
                gq.free()
                Wq = m.weight.detach().float().cpu().numpy().astype(np.float64)
            else:
                Wq = gptq_layer(W, X=X, bits=bits, group_size=group_size, blocksize=128, damp=damp,
                                act_order=act_order, work_dtype=work_dtype)
                m.weight.data.copy_(torch.from_numpy(Wq).to(device=device, dtype=dtype))
            y = W @ X
            layer_errs.append(float(np.linalg.norm(y - Wq @ X) / np.linalg.norm(y)))

        # 用已量化的 block 前向，作为下一 block 的输入（sequential=False 时不做，保持全精度输入）
        if sequential and bi + 1 < len(blocks):
            out = run_block_stream(blk, x, mask=mask)
            streams[bi + 1] = out.detach().to("cpu").to(dtype)
        if verbose:
            print("    block %2d/%d  %.1fs" % (bi + 1, len(blocks), time.time() - t0), flush=True)
    return time.time() - t0, layer_errs


@torch.no_grad()
def quantize_model_rtn(model, bits, group_size):
    t0 = time.time()
    errs = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in n:
            W = m.weight.detach().float().cpu().numpy().astype(np.float64)
            Wq = uniform_quantize(W, bits, group_size)
            m.weight.data.copy_(torch.from_numpy(Wq).to(m.weight.dtype))
    return time.time() - t0, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("OPT_125M_PATH", "hf_models/opt-125m"))
    ap.add_argument("--tag", default="opt-125m")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--configs", default="fp16,rtn4,gptq4,rtn3,gptq3")
    ap.add_argument("--groups", default="128")
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--backend", default="ours", choices=["ours", "official"])
    ap.add_argument("--no-sequential", action="store_true")
    ap.add_argument("--work-dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--x-noise", type=float, default=0.0)
    a = ap.parse_args()

    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    test = open(os.path.join(ROOT, "data", "wikitext2_test.txt"), encoding="utf-8").read()

    model, tok = load_model(a.model, torch.float16, "cuda")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=False)
    calib = calibrate_batches(tok, train, a.tokens)
    val = token_windows(test, tok, 2048)
    print("%s: 校准 %d token × %d 批；测试 %d 窗口" % (a.tag, a.tokens, len(calib), val.shape[0]), flush=True)

    out_csv = os.path.join(RES, "e5_%s.csv" % a.tag)
    rows = []
    FIELDS = ["tag", "bits", "group_size", "ppl", "tokens", "eval_s", "peak_gb", "quant_s", "mean_layer_err"]

    def evaluate(tag, extra):
        batches = [val[i:i + 1] for i in range(val.shape[0])]
        torch.cuda.reset_peak_memory_stats()
        ppl, n_tok, dt = perplexity(model, batches, "cuda")
        mem = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.empty_cache()
        row = dict(tag=tag, bits=16, group_size=0, quant_s=0.0, mean_layer_err=float("nan"))
        row.update(extra)
        row.update(dict(ppl=ppl, tokens=n_tok, eval_s=dt, peak_gb=mem))
        rows.append({k: row[k] for k in FIELDS})
        print("  %-12s PPL %.4f  (%.1f s, 峰值 %.2f GB)" % (tag, ppl, dt, mem), flush=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    cfg = [c.strip() for c in a.configs.split(",") if c.strip()]
    if cfg and cfg[0] == "fp16":
        evaluate("FP16", dict(bits=16, group_size=0, quant_s=0.0))
        cfg = cfg[1:]

    groups = [int(g) for g in a.groups.split(",")]
    for c in cfg:
        bits = int(c[-1])
        for g in groups:
            if c.startswith("rtn"):
                qs, errs = quantize_model_rtn(model, bits, g)
                me = float("nan")
                tag = "RTN-%d/g%d" % (bits, g)
            else:
                qs, errs = quantize_model(model, calib, bits, g, act_order=a.act_order, backend=a.backend, sequential=not a.no_sequential, work_dtype=(np.float32 if a.work_dtype == 'float32' else np.float64), x_noise=a.x_noise)
                me = float(np.mean(errs)) if errs else float("nan")
                tag = "GPTQ-%d/g%d" % (bits, g)
            evaluate(tag, dict(bits=bits, group_size=g, quant_s=qs, mean_layer_err=me))
            # 重新加载模型，避免上一配置的量化累积
            model, tok = load_model(a.model, torch.float16, "cuda")

    print("结果：", out_csv)


if __name__ == "__main__":
    main()
