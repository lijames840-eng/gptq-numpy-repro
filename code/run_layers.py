# -*- coding: utf-8 -*-
"""E1b–E4：在 OPT-125M 的真实层激活上做单层实验（校准与评测文本互不重叠）。

设计要点
- 校准集：WikiText-2 train 前 N token；评测集：WikiText-2 test 前 8192 token。
  两者文本不同，误差是"留出误差"，不是拟合过的训练误差。
- 每个实验只变一个因素，其余固定：bits=4/3、g=128、damp=1%。

产物
  results/layers_main.csv     E1b/E2：层 × bits × 方法
  results/layers_ncal.csv     E3：校准 token 数 × 阻尼
  results/layers_group.csv    E4：分组大小
  figures/fig02b_layer_gain.pdf, fig04b_bits_real.pdf,
          fig05b_ncal_real.pdf, fig07b_group_real.pdf
"""
import csv
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.model_utils import load_model, layer_names, token_windows
from src.gptq_core import gptq_layer
from src.baselines import rtn_layer
from src.metrics import rel_output_error
from src.hessian import build_hessian, condition_number
from src import plots
import matplotlib.pyplot as plt

MODEL = os.environ.get("OPT_125M_PATH", "hf_models/opt-125m")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
N_TOK_CAL, N_TOK_EVAL = 8192, 8192
BITS = [8, 4, 3, 2]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


@torch.no_grad()
def capture(model, batches, names, device="cuda"):
    """一次前向采集多个层的输入激活，返回 {层名: (d_in, tokens) float32}。"""
    store = {n: [] for n in names}
    modmap = dict(model.named_modules())
    handles = []
    for n in names:
        def make(nm):
            def hook(mod, inp, out):
                x = inp[0].detach()
                store[nm].append(x.reshape(-1, x.shape[-1]))
            return hook
        handles.append(modmap[n].register_forward_hook(make(n)))
    for b in batches:
        model(input_ids=b.to(device))
    for h in handles:
        h.remove()
    return {n: torch.cat(v, 0).T.contiguous().cpu().numpy() for n, v in store.items()}


def pick_layers(model, k=6):
    names = [n for n, m in layer_names(model) if n.endswith(("q_proj", "out_proj", "fc1", "fc2"))]
    # 取前 2 层的 q_proj/out_proj/fc1，覆盖不同形状与条件数
    sel = [n for n in names if n.startswith(("model.decoder.layers.0.", "model.decoder.layers.1."))]
    return sel[:k]


def main():
    train = open(os.path.join(ROOT, "data", "wikitext2_train.txt"), encoding="utf-8").read()
    test = open(os.path.join(ROOT, "data", "wikitext2_test.txt"), encoding="utf-8").read()
    model, tok = load_model(MODEL, torch.float16, "cuda")

    cal = token_windows(train, tok, 2048, max_windows=N_TOK_CAL // 2048)
    val = token_windows(test, tok, 2048, max_windows=N_TOK_EVAL // 2048)
    names = pick_layers(model)
    print("层：", names, flush=True)

    Xc_all = capture(model, [cal[i:i + 1] for i in range(cal.shape[0])], names)
    Xe_all = capture(model, [val[i:i + 1] for i in range(val.shape[0])], names)
    Wmap = {n: dict(model.named_modules())[n].weight.detach().float().cpu().numpy().astype(np.float64)
            for n in names}

    # ---------- E1b / E2：层 × bits ----------
    rows = []
    for n in names:
        W, Xc, Xe = Wmap[n], Xc_all[n].astype(np.float64), Xe_all[n].astype(np.float64)
        cond = condition_number(build_hessian(Xc) + 1e-12 * np.eye(Xc.shape[0]))
        for bits in BITS:
            for g in (128, -1):
                Wr = rtn_layer(W, bits, g)
                Wg = gptq_layer(W, X=Xc, bits=bits, group_size=g, damp=0.01)
                rows.append(dict(layer=n, d_in=W.shape[1], d_out=W.shape[0], cond=cond, bits=bits,
                                 group_size=g, method="RTN",
                                 rel_out=rel_output_error(W, Wr, Xe)))
                rows.append(dict(layer=n, d_in=W.shape[1], d_out=W.shape[0], cond=cond, bits=bits,
                                 group_size=g, method="GPTQ",
                                 rel_out=rel_output_error(W, Wg, Xe)))
        print("  done %s" % n, flush=True)
    write_csv(os.path.join(RES, "layers_main.csv"), rows)

    # ---------- E3：校准 token 数 × 阻尼 ----------
    rows3 = []
    focus = names[2] if len(names) > 2 else names[0]
    W = Wmap[focus]
    Xe = Xe_all[focus].astype(np.float64)
    for n_tok in [256, 512, 1024, 2048, 4096, 8192]:
        Xc = Xc_all[focus][:, :n_tok].astype(np.float64)
        for d in [0.0, 1e-3, 1e-2, 1e-1]:
            ok = 1
            try:
                Wg = gptq_layer(W, X=Xc, bits=3, group_size=128, damp=d)
                err = rel_output_error(W, Wg, Xe)
                cond = condition_number(build_hessian(Xc) + 1e-12 * np.eye(Xc.shape[0]))
            except np.linalg.LinAlgError:
                ok, err, cond = 0, np.nan, np.nan
            rows3.append(dict(layer=focus, n_tokens=n_tok, damp=d, bits=3, chol_ok=ok,
                              rel_out=err, cond=cond))
        print("  E3 n_tokens=%d done" % n_tok, flush=True)
    write_csv(os.path.join(RES, "layers_ncal.csv"), rows3)

    # ---------- E4：分组大小 ----------
    rows4 = []
    for n in names[:4]:
        W, Xc, Xe = Wmap[n], Xc_all[n].astype(np.float64), Xe_all[n].astype(np.float64)
        for bits in (4, 3):
            for g in (-1, 128, 64, 32):
                Wg = gptq_layer(W, X=Xc, bits=bits, group_size=g, damp=0.01)
                rows4.append(dict(layer=n, bits=bits, group_size=g,
                                  extra_bits=0.0 if g < 0 else 18.0 / g,
                                  rel_out=rel_output_error(W, Wg, Xe)))
        print("  E4 %s done" % n, flush=True)
    write_csv(os.path.join(RES, "layers_group.csv"), rows4)

    # ---------- 图 ----------
    plots.setup()

    # 图 2b：条件数 vs 降幅（4-bit, g=128）
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for bits, c, mk in ((4, "#2f5d8a", "o"), (3, "#b03a2e", "s")):
        xs, ys = [], []
        for n in names:
            r = [x["rel_out"] for x in rows if x["layer"] == n and x["bits"] == bits and x["group_size"] == 128 and x["method"] == "RTN"][0]
            g_ = [x["rel_out"] for x in rows if x["layer"] == n and x["bits"] == bits and x["group_size"] == 128 and x["method"] == "GPTQ"][0]
            xs.append([x["cond"] for x in rows if x["layer"] == n][0])
            ys.append(100 * (1 - g_ / r))
        ax.semilogx(xs, ys, marker=mk, linestyle="none", color=c, label="%d-bit" % bits)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("校准激活的 $\\mathrm{cond}(H)$")
    ax.set_ylabel("留出误差相对降幅（%）")
    ax.set_title("真实层激活：条件数越大，二阶补偿收益越高")
    ax.legend(frameon=False)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig02b_layer_gain.pdf"))

    # 图 4b：bits vs 误差（真实层，g=128 平均）
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for m, c, mk in (("RTN", "#8c8c8c", "o"), ("GPTQ", "#2f5d8a", "s")):
        y = [np.mean([x["rel_out"] for x in rows if x["method"] == m and x["bits"] == b and x["group_size"] == 128]) for b in BITS]
        ax.semilogy(BITS, y, marker=mk, color=c, label=m)
    ax.set_xlabel("比特数 $b$")
    ax.set_ylabel("留出相对输出误差（6 层均值）")
    ax.set_xticks(BITS)
    ax.legend(frameon=False)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig04b_bits_real.pdf"))

    # 图 5b：校准 token 数 × 阻尼
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for d in sorted({x["damp"] for x in rows3}):
        xs = sorted({x["n_tokens"] for x in rows3})
        ys = []
        for nt in xs:
            v = [x["rel_out"] for x in rows3 if x["n_tokens"] == nt and x["damp"] == d and np.isfinite(x["rel_out"])]
            ys.append(np.mean(v) if v else np.nan)
        ax.plot(xs, ys, marker="o", label=("damp=0（无阻尼）" if d == 0 else "damp=%.0e" % d))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("校准 token 数")
    ax.set_ylabel("留出相对输出误差（3-bit）")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig05b_ncal_real.pdf"))

    # 图 7b：分组（真实层平均）
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for bits, c, mk in ((4, "#2f5d8a", "o"), (3, "#b03a2e", "s")):
        xs = sorted({x["extra_bits"] for x in rows4 if x["bits"] == bits})
        ys = [np.mean([x["rel_out"] for x in rows4 if x["bits"] == bits and x["extra_bits"] == e]) for e in xs]
        ax.plot(xs, ys, marker=mk, color=c, label="%d-bit" % bits)
    ax.set_xlabel("额外比特 / 权重（$18/g$）")
    ax.set_ylabel("留出相对输出误差（4 层均值）")
    ax.legend(frameon=False)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig07b_group_real.pdf"))

    print("完成")


if __name__ == "__main__":
    main()
