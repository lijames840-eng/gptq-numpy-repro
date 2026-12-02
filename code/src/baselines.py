# -*- coding: utf-8 -*-
"""基线方法。"""
import numpy as np

from .quantizer import uniform_quantize


def rtn_layer(W, bits, group_size=-1, symmetric=False):
    """Round-to-nearest：逐元素独立舍入，与 GPTQ 使用同一网格。"""
    return uniform_quantize(W, bits, group_size, symmetric)


def columnwise_rtn(W, bits, group_size=-1):
    """按列顺序逐列舍入但不做任何补偿（用于隔离"补偿"本身的贡献）。"""
    d_out, d_in = W.shape
    out = np.empty_like(W, dtype=np.float64)
    for j in range(d_in):
        out[:, j] = uniform_quantize(W[:, j:j + 1], bits, group_size).ravel()
    return out
