# -*- coding: utf-8 -*-
"""合成实验 E1–E4：机理、比特、稳健性、分组粒度。

协议（重要）：H 由校准集 X_cal 估计，相对输出误差一律在**独立留出集 X_eval** 上度量，
避免把"在拟合过的校准集上的误差"当成泛化误差。

输出：
  results/e1_raw.csv, e2_bits.csv, e3_calib_damp.csv, e4_group.csv
  figures/fig02_e1_corr.pdf, fig03_e1_columnwise.pdf, fig04_bits.pdf,
          fig05_calib_damp.pdf, fig06_chol_success.pdf, fig07_group.pdf
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.hessian import build_hessian, damp_hessian, condition_number
from src.gptq_core import gptq_layer
from src.baselines import rtn_layer
from src.metrics import rel_output_error, rel_weight_error
from src.synthetic_data import make_split
from src import plots
import matplotlib.pyplot as plt

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

X_KINDS = [("iid", "独立高斯"), ("corr", "强相关"), ("lowrank", "低秩")]
BITS = [8, 4, 3, 2]
D_OUT, D_IN, N_CAL, N_EVAL = 256, 512, 256, 2048


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def e1(seeds=5):
    rows = []
    for kind, _ in X_KINDS:
        for seed in range(seeds):
            W, Xc, Xe = make_split(D_OUT, D_IN, N_CAL, kind, seed=seed, n_eval=N_EVAL)
            for bits in BITS:
                base = dict(x_kind=kind, seed=seed, bits=bits, d_out=D_OUT, d_in=D_IN,
                            n_cal=N_CAL, n_eval=N_EVAL)
                Wr = rtn_layer(W, bits, -1)
                rows.append(dict(base, method="RTN",
                                 rel_out=rel_output_error(W, Wr, Xe),
                                 rel_w=rel_weight_error(W, Wr), time_s=0.0))
                t0 = time.perf_counter()
                Wg = gptq_layer(W, X=Xc, bits=bits, group_size=-1, blocksize=128, damp=0.01)
                rows.append(dict(base, method="GPTQ",
                                 rel_out=rel_output_error(W, Wg, Xe),
                                 rel_w=rel_weight_error(W, Wg), time_s=time.perf_counter() - t0))
        print("  E1 %-8s done" % kind, flush=True)
    write_csv(os.path.join(RES, "e1_raw.csv"), rows, list(rows[0].keys()))
    return rows


def fig_e1(rows):
    plots.setup()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
    width = 0.36
    for ax, (kind, cn) in zip(axes, X_KINDS):
        sub = [r for r in rows if r["x_kind"] == kind]
        means = {}
        for m in ("RTN", "GPTQ"):
            means[m] = [np.mean([r["rel_out"] for r in sub if r["method"] == m and r["bits"] == b]) for b in BITS]
        x = np.arange(len(BITS))
        ax.bar(x - width / 2, means["RTN"], width, label="RTN", color="#8c8c8c", edgecolor="black", linewidth=0.5)
        ax.bar(x + width / 2, means["GPTQ"], width, label="GPTQ", color="#2f5d8a", edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["%d-bit" % b for b in BITS])
        ax.set_title(cn, fontsize=9)
        plots.corner_labels(ax, "比特数")
    plots.corner_labels(axes[0], None, "相对输出误差")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig02_e1_corr.pdf"))


def fig_e1_column(seed=0, bits=3):
    """补偿机制可视化：逐列权重误差范数（GPTQ 把误差推向后列）。"""
    W, Xc, Xe = make_split(D_OUT, D_IN, N_CAL, "corr", seed=seed, n_eval=N_EVAL)
    Wr = rtn_layer(W, bits, -1)
    Wg = gptq_layer(W, X=Xc, bits=bits, group_size=-1, blocksize=128, damp=0.01)
    er = np.linalg.norm(W - Wr, axis=0)
    eg = np.linalg.norm(W - Wg, axis=0)

    plots.setup()
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
    idx = np.arange(D_IN)
    ax[0].plot(idx, er / er.mean(), label="RTN", color="#8c8c8c", linewidth=1.0)
    ax[0].plot(idx, eg / eg.mean(), label="GPTQ", color="#2f5d8a", linewidth=1.0)
    plots.corner_labels(ax[0], "权重列下标 $j$", "逐列误差范数（归一化）")
    ax[0].set_title("逐列误差分布", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8)

    cum_r = np.cumsum(er ** 2) / np.sum(er ** 2)
    cum_g = np.cumsum(eg ** 2) / np.sum(eg ** 2)
    ax[1].plot(idx, cum_r, label="RTN", color="#8c8c8c", linewidth=1.0)
    ax[1].plot(idx, cum_g, label="GPTQ", color="#2f5d8a", linewidth=1.0)
    plots.corner_labels(ax[1], "权重列下标 $j$", "累计误差占比")
    ax[1].set_title("累计误差曲线", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig03_e1_columnwise.pdf"))


def e2(seeds=5):
    rows = []
    for seed in range(seeds):
        W, Xc, Xe = make_split(D_OUT, D_IN, N_CAL, "corr", seed=200 + seed, n_eval=N_EVAL)
        for bits in BITS:
            for g in (-1, 128):
                Wr = rtn_layer(W, bits, g)
                Wg = gptq_layer(W, X=Xc, bits=bits, group_size=g, blocksize=128, damp=0.01)
                rows.append(dict(seed=seed, bits=bits, group_size=g, method="RTN",
                                 rel_out=rel_output_error(W, Wr, Xe)))
                rows.append(dict(seed=seed, bits=bits, group_size=g, method="GPTQ",
                                 rel_out=rel_output_error(W, Wg, Xe)))
    write_csv(os.path.join(RES, "e2_bits.csv"), rows, list(rows[0].keys()))
    return rows


def fig_e2(rows):
    plots.setup()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for m, c in (("RTN", "#8c8c8c"), ("GPTQ", "#2f5d8a")):
        y = [np.mean([r["rel_out"] for r in rows if r["method"] == m and r["bits"] == b and r["group_size"] == -1]) for b in BITS]
        ax.semilogy(BITS, y, marker="o", label=m, color=c)
    plots.corner_labels(ax, "比特数 $b$", "相对输出误差", y_x=-0.22)
    ax.set_xticks(BITS)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax2 = ax.twinx()
    ax2.bar(BITS, [16 / b for b in BITS], alpha=0.18, color="#4a7a4a", width=0.5)
    plots.corner_ylabel_right(ax2, "压缩率（$\\times$FP16）")
    ax2.grid(False)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig04_bits.pdf"))


def e3(seeds=3):
    rows = []
    ns = [16, 32, 64, 128, 256]
    damps = [0.0, 1e-3, 1e-2, 1e-1]
    for seed in range(seeds):
        for n in ns:
            W, Xc, Xe = make_split(D_OUT, D_IN, n, "iid", seed=300 + seed, n_eval=N_EVAL)
            H = build_hessian(Xc)
            for d in damps:
                ok, err, cond, lam = True, np.nan, np.nan, 0.0
                try:
                    Wg, log = gptq_layer(W, X=Xc, bits=3, group_size=-1, blocksize=128,
                                         damp=d, return_log=True)
                    err = rel_output_error(W, Wg, Xe)
                    cond = log["cond_Hd"]
                    lam = log["lam"]
                except np.linalg.LinAlgError:
                    ok = False
                rows.append(dict(seed=seed, n=n, damp=d, bits=3, chol_ok=int(ok),
                                 rel_out=err, cond=cond, lam=lam))
            print("  E3 seed=%d n=%d done" % (seed, n), flush=True)
    write_csv(os.path.join(RES, "e3_calib_damp.csv"), rows, list(rows[0].keys()))
    return rows


def fig_e3(rows):
    plots.setup()
    ns = sorted({r["n"] for r in rows})
    damps = sorted({r["damp"] for r in rows})
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for d in damps:
        y = []
        for n in ns:
            v = [r["rel_out"] for r in rows if r["n"] == n and r["damp"] == d and np.isfinite(r["rel_out"])]
            y.append(np.mean(v) if v else np.nan)
        ax.plot(ns, y, marker="o", label=("damp=0（无阻尼）" if d == 0 else "damp=%.0e" % d))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    plots.corner_labels(ax, "校准样本数 $n$", "相对输出误差", y_x=-0.38)
    ax.legend(frameon=False, fontsize=8)
    ax2 = ax.twinx()
    cond = []
    for n in ns:
        v = [r["cond"] for r in rows if r["n"] == n and r["damp"] == 1e-2 and np.isfinite(r["cond"])]
        cond.append(np.mean(v) if v else np.nan)
    ax2.semilogy(ns, cond, linestyle="--", color="#b07a3a", linewidth=1.0)
    plots.corner_ylabel_right(ax2, "$\\mathrm{cond}(H_d)$")
    ax2.grid(False)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig05_calib_damp.pdf"))

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    mat = np.array([[np.mean([r["chol_ok"] for r in rows if r["n"] == n and r["damp"] == d]) for d in damps] for n in ns])
    # 用 pcolormesh 而非 imshow：imshow 会在 PDF 里嵌入低分辨率位图，pcolormesh 保持全矢量
    xedges = np.arange(len(damps) + 1) - 0.5
    yedges = np.arange(len(ns) + 1) - 0.5
    im = ax.pcolormesh(xedges, yedges, mat, cmap="Blues", vmin=0, vmax=1, shading="flat")
    ax.invert_yaxis()
    ax.set_xticks(range(len(damps)))
    ax.set_xticklabels(["0"] + ["%.0e" % d for d in damps[1:]])
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels(ns)
    plots.corner_labels(ax, "阻尼比例 $\\lambda/\\mathrm{mean}(\\mathrm{diag}H)$", "校准样本数 $n$")
    for i in range(len(ns)):
        for j in range(len(damps)):
            ax.text(j, i, "%.0f" % mat[i, j], ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] > 0.5 else "black")
    ax.grid(False)
    # 不放 colorbar：它会被 matplotlib 渲染成 16px 宽的位图条，破坏“全矢量”；
    # 每格已标注 0/1，色深只作辅助。
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig06_chol_success.pdf"))


def e4(seeds=5):
    rows = []
    groups = [-1, 128, 64, 32]
    for seed in range(seeds):
        W, Xc, Xe = make_split(D_OUT, D_IN, N_CAL, "corr", seed=400 + seed, n_eval=N_EVAL)
        for bits in (4, 3):
            for g in groups:
                Wg = gptq_layer(W, X=Xc, bits=bits, group_size=g, blocksize=128, damp=0.01)
                rows.append(dict(seed=seed, bits=bits, group_size=g,
                                 extra_bits=0.0 if g < 0 else 18.0 / g,
                                 rel_out=rel_output_error(W, Wg, Xe)))
    write_csv(os.path.join(RES, "e4_group.csv"), rows, list(rows[0].keys()))
    return rows


def fig_e4(rows):
    plots.setup()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for bits, c, mk in ((4, "#2f5d8a", "o"), (3, "#b03a2e", "s")):
        sub = [r for r in rows if r["bits"] == bits]
        xs = sorted({r["extra_bits"] for r in sub})
        y = [np.mean([r["rel_out"] for r in sub if r["extra_bits"] == x]) for x in xs]
        ax.plot(xs, y, marker=mk, color=c, label="%d-bit" % bits)
    plots.corner_labels(ax, "额外比特 / 权重（$18/g$）", "相对输出误差")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig07_group.pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["all", "e1", "e2", "e3", "e4"])
    a = ap.parse_args()
    t0 = time.time()
    if a.only in ("all", "e1"):
        print("[E1] 相关性 × 比特", flush=True)
        rows = e1()
        fig_e1(rows)
        fig_e1_column()
    if a.only in ("all", "e2"):
        print("[E2] 比特数与压缩率", flush=True)
        fig_e2(e2())
    if a.only in ("all", "e3"):
        print("[E3] 校准样本数 × 阻尼", flush=True)
        fig_e3(e3())
    if a.only in ("all", "e4"):
        print("[E4] 分组大小", flush=True)
        fig_e4(e4())
    print("done in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
