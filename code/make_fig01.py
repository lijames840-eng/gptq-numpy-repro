# -*- coding: utf-8 -*-
"""图 1：GPTQ 方法流程图（预处理 → 逐列循环 → 评测），含 RTN 基线注记。

只画流程，不依赖任何实验数据；输出 figures/fig01_pipeline.pdf。
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src import plots

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


def box(ax, x, y, w, h, text, fs=7.3, ls="-", face="white", lw=0.9, pad=0.014):
    p = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=%.3f,rounding_size=0.016" % pad,
        linewidth=lw, edgecolor="black", facecolor=face, linestyle=ls, zorder=2,
    )
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.6, zorder=3)


def arrow(ax, p1, p2, ls="-", lw=0.9, ms=8):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        linestyle=ls, color="black", shrinkA=1.5, shrinkB=1.5, zorder=1,
    ))


def seg(ax, p1, p2, ls="-", lw=0.9):
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", lw=lw, ls=ls, zorder=1,
            solid_capstyle="round")


def main():
    plots.setup(font_size=8)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------- 第一带：预处理 ----------
    y1 = 0.885
    box(ax, 0.140, y1, 0.215, 0.130,
        "校准输入 $X$\n层输入激活，$n$ 个 token")
    box(ax, 0.400, y1, 0.205, 0.130,
        "二阶统计量\n$H=2XX^{\\top}+\\lambda I$")
    box(ax, 0.655, y1, 0.205, 0.130,
        "阻尼与 Cholesky\n$H^{-1}=U^{\\top}U$（$U$ 上三角）")
    box(ax, 0.890, y1, 0.155, 0.130,
        "惰性分块\n$B=128$")

    arrow(ax, (0.248, y1), (0.296, y1))
    arrow(ax, (0.503, y1), (0.551, y1))
    arrow(ax, (0.758, y1), (0.811, y1))

    # ---------- 第二带：逐列循环 ----------
    bx0, bx1, by0, by1 = 0.016, 0.984, 0.300, 0.720
    ax.add_patch(FancyBboxPatch(
        (bx0, by0), bx1 - bx0, by1 - by0,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        linewidth=0.9, edgecolor="black", facecolor="#f2f2f2",
        linestyle=(0, (4, 2.5)), zorder=0,
    ))
    ax.text(0.038, 0.678,
            "逐列循环  $q=1\\ldots d_{in}$   输入 $W$ 与 $H^{-1}$；块内只更新到列块末尾，块外用一次矩阵乘补齐",
            ha="left", va="center", fontsize=7.3, zorder=3)

    y2 = 0.500
    box(ax, 0.150, y2, 0.250, 0.210,
        "① 量化当前列\n$w_q\\ \\rightarrow\\ q(w_q)$\nper-row 或分组网格")
    box(ax, 0.437, y2, 0.250, 0.210,
        "② 求该列的补偿量\n$\\delta_q=(w_q-q(w_q))\\,/\\,[H^{-1}]_{qq}$\n$\\delta_q$ 即该列误差")
    box(ax, 0.800, y2, 0.360, 0.210,
        "③ 把误差外推到剩余列\n$W_{:,q+1:}\\ =\\ W_{:,q+1:}-\\delta_q\\,(H^{-1})_{q,q+1:}$\n未量化的列吸收该误差")

    arrow(ax, (0.276, y2), (0.311, y2))
    arrow(ax, (0.563, y2), (0.619, y2))

    # 回边 q <- q+1
    seg(ax, (0.800, 0.395), (0.800, 0.355))
    seg(ax, (0.800, 0.355), (0.150, 0.355))
    arrow(ax, (0.150, 0.355), (0.150, 0.395))
    ax.text(0.490, 0.325, "$q\\leftarrow q+1$（块内继续；块末进入下一块）",
            ha="center", va="center", fontsize=7.0, zorder=3)

    # 预处理 -> 循环
    arrow(ax, (0.655, 0.818), (0.655, 0.714))

    # ---------- 第三带：输出与评测 ----------
    y3 = 0.180
    box(ax, 0.280, y3, 0.440, 0.135,
        "量化后权重 $\\hat{W}$\n块末一次矩阵乘补齐块外列，与逐列更新结果相同")
    box(ax, 0.755, y3, 0.400, 0.135,
        "评测：层输出误差 $\\|(W-\\hat{W})X\\|_F\\,/\\,\\|WX\\|_F$\n→ 全模型困惑度（WikiText-2）")

    arrow(ax, (0.410, 0.298), (0.410, 0.250))
    arrow(ax, (0.502, y3), (0.552, y3))

    # ---------- 基线注记 ----------
    ax.add_patch(FancyBboxPatch(
        (0.100, 0.012), 0.800, 0.064,
        boxstyle="round,pad=0.005,rounding_size=0.015",
        linewidth=0.8, edgecolor="#555555", facecolor="white",
        linestyle=(0, (2, 2)), zorder=1,
    ))
    ax.text(0.500, 0.044,
            "对照基线 RTN：同一网格逐元素舍入，跳过 ② 与 ③ 两步，即无二阶误差补偿",
            ha="center", va="center", fontsize=7.2, color="#333333", zorder=2)

    path = plots.save(fig, os.path.join(FIG, "fig01_pipeline.pdf"))
    print("saved", path)


if __name__ == "__main__":
    main()
