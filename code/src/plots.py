# -*- coding: utf-8 -*-
"""全部实验图的统一样式：中文字体、PDF 矢量输出。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]


def setup(font_size=10):
    plt.rcParams.update({
        "font.sans-serif": CJK_FONTS,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "font.size": font_size,
        "axes.titlesize": font_size + 1,
        "axes.labelsize": font_size,
        "legend.fontsize": font_size - 1,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "figure.dpi": 140,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
    })


def save(fig, path):
    """只允许 PDF / SVG 矢量输出（避免位图陷阱）。"""
    if not str(path).lower().endswith((".pdf", ".svg")):
        raise ValueError("实验图必须输出 PDF 或 SVG 矢量文件: %s" % path)
    fig.savefig(path)
    plt.close(fig)
    return path


XLABEL_SZ = 8
YLABEL_SZ = 8


def corner_labels(ax, xlabel=None, ylabel=None, size=8, y_x=-0.16):
    """轴标题缩小并靠角：x 轴贴右下、y 轴贴左上。y_x 按刻度宽度调。"""
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=size, x=1.0, ha="right", labelpad=2)
        ax.xaxis.label.set_verticalalignment("top")
    if ylabel is not None:
        ax.set_ylabel("")
        ax.text(y_x, 0.99, ylabel, transform=ax.transAxes, rotation=90,
                va="top", ha="center", fontsize=size, clip_on=False)


def corner_ylabel_right(ax, text, size=8, x=1.02):
    """双轴图右轴的标题：缩小、横排、贴轴右上角外侧。"""
    ax.set_ylabel("")
    ax.text(x, 1.0, text, transform=ax.transAxes, rotation=0,
            va="bottom", ha="left", fontsize=size, clip_on=False)
