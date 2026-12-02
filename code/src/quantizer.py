# -*- coding: utf-8 -*-
"""对称 / 非对称均匀量化器。

设计要点（与论文及官方实现一致）：
1. 量化网格由**原始权重**一次性确定，之后不再根据被修改的权重重新估计；
2. 支持 per-row（group_size = -1）与 per-row-per-group（group_size = g）；
3. GPTQ 逐列量化时复用同一套 scale / zero，保证与 RTN 基线用同一网格，比较公平。
"""
import numpy as np


def make_grid(w, bits, group_size=-1, symmetric=False):
    """由原始权重 w (d_out, d_in) 计算每行（每组）的 scale / zero。

    返回 scale, zero，形状均为 (d_out, n_groups)。
    非对称网格：q ∈ [0, 2^b - 1]，deq = (q - zero) * scale
    对称网格  ：q ∈ [-(2^(b-1)-1), 2^(b-1)-1]，deq = q * scale
    """
    w = np.asarray(w, dtype=np.float64)
    d_out, d_in = w.shape
    if group_size is None or group_size <= 0 or group_size >= d_in:
        group_size = d_in
    n_groups = int(np.ceil(d_in / group_size))
    pad = n_groups * group_size - d_in
    wp = np.pad(w, ((0, 0), (0, pad)), mode="constant") if pad else w
    blocks = wp.reshape(d_out, n_groups, group_size)

    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        amax = np.maximum(np.abs(blocks).max(axis=2), 1e-12)
        scale = amax / qmax
        zero = np.zeros_like(scale)
    else:
        qmax = 2 ** bits - 1
        # 与官方实现一致：min/max 都夹到 0（保证量化区间包含 0），并处理全零行
        lo = np.minimum(blocks.min(axis=2), 0.0)
        hi = np.maximum(blocks.max(axis=2), 0.0)
        allzero = (lo == 0) & (hi == 0)
        lo[allzero] = -1.0
        hi[allzero] = 1.0
        scale = (hi - lo) / qmax
        scale = np.where(scale < 1e-12, 1e-12, scale)
        zero = np.round(-lo / scale)

    return scale, zero, group_size


def quantize_col(w_col, scale, zero, bits, symmetric=False):
    """用给定网格量化一列权重（长度 d_out），返回反量化值。"""
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        q = np.clip(np.round(w_col / scale), -qmax, qmax)
        return q * scale
    qmax = 2 ** bits - 1
    q = np.clip(np.round(w_col / scale) + zero, 0, qmax)
    return (q - zero) * scale


def uniform_quantize(w, bits, group_size=-1, symmetric=False):
    """整矩阵的朴素量化（RTN 基线），返回反量化后的矩阵。"""
    w = np.asarray(w, dtype=np.float64)
    d_out, d_in = w.shape
    scale, zero, g = make_grid(w, bits, group_size, symmetric)
    out = np.empty_like(w)
    for j in range(d_in):
        gi = min(j // g, scale.shape[1] - 1)
        out[:, j] = quantize_col(w[:, j], scale[:, gi], zero[:, gi], bits, symmetric)
    return out


def bits_per_weight(bits, group_size, scale_bits=16, zero_bits=2):
    """理论每权重比特数：b + (16 + 2) / g；不分组时为 b。"""
    if group_size is None or group_size <= 0:
        return float(bits)
    return bits + (scale_bits + zero_bits) / group_size
