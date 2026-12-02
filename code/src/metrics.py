# -*- coding: utf-8 -*-
"""评价指标：输出误差、权重误差、压缩率、困惑度。"""
import numpy as np


def rel_output_error(W, Wq, X):
    """||WX - WqX||_F / ||WX||_F"""
    Y = W @ X
    return float(np.linalg.norm(Y - Wq @ X) / max(np.linalg.norm(Y), 1e-12))


def rel_weight_error(W, Wq):
    return float(np.linalg.norm(W - Wq) / max(np.linalg.norm(W), 1e-12))


def compression_ratio(W, bits, group_size, fp_bits=16):
    """相对 FP16 的压缩倍数。"""
    from .quantizer import bits_per_weight
    return float(fp_bits / bits_per_weight(bits, group_size))


def uniform_grid_fraction(Wq, scale, zero, bits, symmetric=False):
    """校验：反量化值是否都落在网格上（用于单元测试）。"""
    if symmetric:
        resid = Wq / scale - np.round(Wq / scale)
    else:
        resid = (Wq / scale + zero) - np.round(Wq / scale + zero)
    return float(np.max(np.abs(resid)))


def perplexity_from_nll(nll_sum, n_tokens):
    return float(np.exp(nll_sum / n_tokens))
