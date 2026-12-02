# -*- coding: utf-8 -*-
"""合成数据：可控相关结构的权重与校准输入。

三种 X 结构对应实验 E1：
  iid      独立标准高斯
  corr     强相关（低秩因子 + 小噪声），条件数可控
  lowrank  严格低秩（rank = r），用于制造 H 秩亏
"""
import numpy as np


def make_weight(d_out, d_in, kind="gauss", rng=None, rank=None):
    rng = rng or np.random.default_rng(0)
    if kind == "gauss":
        return rng.standard_normal((d_out, d_in))
    if kind == "lowrank":
        r = rank or max(1, min(d_out, d_in) // 4)
        return rng.standard_normal((d_out, r)) @ rng.standard_normal((r, d_in)) / np.sqrt(r)
    raise ValueError(kind)


def make_calibration(d_in, n, kind="iid", rng=None, noise=0.1, rank=8):
    rng = rng or np.random.default_rng(0)
    if kind == "iid":
        return rng.standard_normal((d_in, n))
    if kind == "corr":
        Z = rng.standard_normal((rank, n))
        A = rng.standard_normal((d_in, rank))
        return A @ Z + noise * rng.standard_normal((d_in, n))
    if kind == "lowrank":
        Z = rng.standard_normal((rank, n))
        A = rng.standard_normal((d_in, rank))
        return A @ Z
    raise ValueError(kind)


def make_pair(d_out=256, d_in=512, n=256, kind="iid", seed=0):
    rng = np.random.default_rng(seed)
    W = make_weight(d_out, d_in, "gauss", rng)
    X = make_calibration(d_in, n, kind, rng)
    return W, X


def make_split(d_out=256, d_in=512, n_cal=256, kind="iid", seed=0, n_eval=2048):
    """返回 (W, X_cal, X_eval)。

    校准集与评测集来自**同一分布但相互独立**：H 由 X_cal 估计，
    相对输出误差在 X_eval 上度量，避免把"训练误差"当成"泛化误差"。
    """
    rng = np.random.default_rng(seed)
    W = make_weight(d_out, d_in, "gauss", rng)
    X_cal = make_calibration(d_in, n_cal, kind, rng)
    X_eval = make_calibration(d_in, n_eval, kind, rng)
    return W, X_cal, X_eval
