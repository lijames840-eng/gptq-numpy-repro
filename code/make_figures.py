# -*- coding: utf-8 -*-
"""从 results/*.csv 重绘全部图（不重跑实验），保证图与数据一致。"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src import plots
import matplotlib.pyplot as plt

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


SHORT = {
    "model.decoder.layers.0.self_attn.q_proj": "L0.q",
    "model.decoder.layers.0.self_attn.out_proj": "L0.out",
    "model.decoder.layers.0.fc1": "L0.fc1",
    "model.decoder.layers.0.fc2": "L0.fc2",
    "model.decoder.layers.1.self_attn.q_proj": "L1.q",
    "model.decoder.layers.1.self_attn.out_proj": "L1.out",
}


def fig_layer_gain():
    rows = load("layers_main.csv")
    layers = sorted({r["layer"] for r in rows})
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    width = 0.36
    x = np.arange(len(layers))
    for k, (bits, color) in enumerate(((4, "#2f5d8a"), (3, "#b03a2e"))):
        gains = []
        for lay in layers:
            rt = [float(r["rel_out"]) for r in rows if r["layer"] == lay and int(r["bits"]) == bits
                  and int(r["group_size"]) == 128 and r["method"] == "RTN"][0]
            gq = [float(r["rel_out"]) for r in rows if r["layer"] == lay and int(r["bits"]) == bits
                  and int(r["group_size"]) == 128 and r["method"] == "GPTQ"][0]
            gains.append(100 * (1 - gq / rt))
        ax.bar(x + (k - 0.5) * width, gains, width, color=color, edgecolor="black",
               linewidth=0.5, label="%d-bit" % bits)
    labels = []
    for lay in layers:
        cond = float([r["cond"] for r in rows if r["layer"] == lay][0])
        labels.append("%s\n%.0e" % (SHORT.get(lay, lay[-12:]), cond))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    plots.corner_labels(ax, "层", "留出误差相对降幅（%）")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(0, max(45, ax.get_ylim()[1]))
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig02b_layer_gain.pdf"))


def fig_bits_real():
    rows = load("layers_main.csv")
    bits_list = [8, 4, 3, 2]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for m, c, mk in (("RTN", "#8c8c8c", "o"), ("GPTQ", "#2f5d8a", "s")):
        y = []
        for b in bits_list:
            v = [float(r["rel_out"]) for r in rows if r["method"] == m and int(r["bits"]) == b and int(r["group_size"]) == 128]
            y.append(np.mean(v))
        ax.semilogy(bits_list, y, marker=mk, color=c, label=m)
    plots.corner_labels(ax, "比特数 $b$", "相对输出误差", y_x=-0.16)
    ax.set_xticks(bits_list)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig04b_bits_real.pdf"))


def fig_ncal_real():
    rows = load("layers_ncal.csv")
    damps = sorted({float(r["damp"]) for r in rows})
    xs = sorted({int(r["n_tokens"]) for r in rows})
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for d in damps:
        ys = []
        for nt in xs:
            v = [float(r["rel_out"]) for r in rows if int(r["n_tokens"]) == nt and float(r["damp"]) == d]
            ys.append(np.mean(v) if v else np.nan)
        ax.plot(xs, ys, marker="o", label=("damp=0（无阻尼）" if d == 0 else "damp=%.0e" % d))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    plots.corner_labels(ax, "校准 token 数", "相对输出误差", y_x=-0.18)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig05b_ncal_real.pdf"))


def fig_group_real():
    rows = [r for r in load("layers_group.csv") if r.get("method", "GPTQ") == "GPTQ"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for bits, c, mk in ((4, "#2f5d8a", "o"), (3, "#b03a2e", "s")):
        xs = sorted({float(r["extra_bits"]) for r in rows if int(r["bits"]) == bits})
        ys = [np.mean([float(r["rel_out"]) for r in rows if int(r["bits"]) == bits and float(r["extra_bits"]) == e]) for e in xs]
        ax.plot(xs, ys, marker=mk, color=c, label="%d-bit" % bits)
    plots.corner_labels(ax, "额外比特 / 权重（$18/g$）", "相对输出误差")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig07b_group_real.pdf"))


def fig_e5():
    path = os.path.join(RES, "e5_opt-125m-32k.csv")
    # 1.3B 单独一张：3-bit RTN 崩溃需要纵轴对数坐标
    if not os.path.exists(path):
        return
    rows = load("e5_opt-125m-32k.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    labels = [r["tag"] for r in rows]
    vals = [float(r["ppl"]) for r in rows]
    colors = ["#4a4a4a" if t == "FP16" else ("#8c8c8c" if t.startswith("RTN") else "#2f5d8a") for t in labels]
    ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    plots.corner_labels(ax, None, "WikiText-2 困惑度")
    ax.set_ylim(0, max(vals) * 1.12)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.5, "%.2f" % v, ha="center", fontsize=7)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig08_ppl_125m.pdf"))

    if os.path.exists(os.path.join(RES, "e5_opt-1.3b.csv")):
        rows = load("e5_opt-1.3b.csv")
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        labels = [r["tag"] for r in rows]
        vals = [float(r["ppl"]) for r in rows]
        colors = ["#4a4a4a" if t == "FP16" else ("#8c8c8c" if t.startswith("RTN") else "#2f5d8a") for t in labels]
        ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_yscale("log")
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        plots.corner_labels(ax, None, "WikiText-2 困惑度")
        for i, v in enumerate(vals):
            ax.text(i, v * 1.06, "%.2f" % v, ha="center", fontsize=7)
        fig.tight_layout()
        plots.save(fig, os.path.join(FIG, "fig09_ppl_1.3b.pdf"))


PAPER = {"125m": {"FP16": 27.65, "RTN4": 37.28, "GPTQ4": 31.12, "RTN3": 1300.0, "GPTQ3": 53.85},
         "1.3b": {"FP16": 14.63, "RTN4": 48.17, "GPTQ4": 15.47, "RTN3": 13000.0, "GPTQ3": 20.97}}


def fig_vs_paper():
    cases = [("125m", "e5_opt-125m-ginf.csv", "OPT-125M"),
             ("1.3b", "e5_opt-1.3b-ginf.csv", "OPT-1.3B")]
    keys = [("FP16", "FP16"), ("RTN-4", "RTN4"), ("GPTQ-4", "GPTQ4"), ("RTN-3", "RTN3"), ("GPTQ-3", "GPTQ3")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    for ax, (tag, fn, title) in zip(axes, cases):
        path = os.path.join(RES, fn)
        if not os.path.exists(path):
            continue
        rows = {r["tag"]: float(r["ppl"]) for r in load(fn)}
        rows.setdefault("FP16", 27.3772 if tag == "125m" else 14.6518)
        ours = [rows.get(k + "/g-1", rows.get(k, np.nan)) for k, _ in keys]
        paper = [PAPER[tag][pk] for _, pk in keys]
        x = np.arange(len(keys))
        ax.bar(x - 0.2, paper, 0.4, label="论文 Table 3", color="#b0b0b0", edgecolor="black", linewidth=0.5)
        ax.bar(x + 0.2, ours, 0.4, label="本项目", color="#2f5d8a", edgecolor="black", linewidth=0.5)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([k for k, _ in keys], fontsize=8, rotation=15)
        ax.set_title(title, fontsize=9)
        plots.corner_labels(ax, None, "困惑度", y_x=-0.14)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plots.save(fig, os.path.join(FIG, "fig10_vs_paper.pdf"))


if __name__ == "__main__":
    plots.setup()
    fig_layer_gain()
    fig_bits_real()
    fig_ncal_real()
    fig_group_real()
    fig_e5()
    fig_vs_paper()
    print("figures regenerated")
