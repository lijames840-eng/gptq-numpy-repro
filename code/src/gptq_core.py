# -*- coding: utf-8 -*-
"""GPTQ 核心：逐列量化 + 二阶误差补偿。

三种实现，用于互相核验：
  mode="chol"      ：论文算法 1，H^{-1} = U^T U，用 U 的行 + 惰性分块（默认，正式实验用）
  mode="downdate"  ：教科书 OBS，逐次秩一降级 H^{-1}（等价性参照，慢，仅测试用）
  mode="rtn"       ：逐元素舍入，无补偿（基线）
"""
import numpy as np

from .hessian import build_hessian, damp_hessian, cholesky_upper_inverse, inverse
from .quantizer import make_grid, quantize_col


def gptq_layer(W, X=None, H=None, bits=4, group_size=-1, blocksize=128,
               damp=0.01, mode="chol", act_order=False, return_log=False, work_dtype=np.float64):
    """对单个线性层做 GPTQ 量化。

    参数
    ----
    W : (d_out, d_in) 权重
    X : (d_in, n) 校准输入（与 H 二选一）
    H : (d_in, d_in) 预先构造的 Gram 矩阵
    bits : 比特数
    group_size : 分组大小，<=0 或 >= d_in 表示不分组
    blocksize : 惰性分块的块宽 B（仅 mode="chol" 生效）
    damp : 阻尼比例，相对 mean(diag(H))
    mode : "chol" | "downdate" | "rtn"
    act_order : 是否按 diag(H) 降序重排量化顺序（论文未用，官方实现有此选项）

    返回
    ----
    Wq : (d_out, d_in) 反量化后的权重
    log : dict（return_log=True 时）
    """
    W0 = np.array(W, dtype=work_dtype)
    d_out, d_in = W0.shape

    if mode == "rtn":
        scale, zero, g = make_grid(W0, bits, group_size)
        Wq = np.empty_like(W0)
        for j in range(d_in):
            gi = min(j // g, scale.shape[1] - 1)
            Wq[:, j] = quantize_col(W0[:, j], scale[:, gi], zero[:, gi], bits)
        return (Wq, {"mode": mode}) if return_log else Wq

    if H is None:
        H = build_hessian(X)
    Hd, lam, dead = damp_hessian(H, damp)
    Hd = Hd.astype(work_dtype)

    # 网格由原始权重决定
    scale, zero, g = make_grid(W0, bits, group_size)

    perm = np.arange(d_in)
    if act_order:
        perm = np.argsort(-np.diag(Hd), kind="stable")

    W1 = W0[:, perm].copy()
    Hp = Hd[np.ix_(perm, perm)]
    col_group = (perm // g).astype(int)

    Wq = np.zeros_like(W1)
    err_hist = []

    # 转置布局：(d_in, d_out)，使按"列"的更新变成按"行"，内存连续、BLAS 才能走快路径
    WT = np.ascontiguousarray(W1.T)
    QT = np.zeros_like(WT)

    if mode == "chol":
        M = cholesky_upper_inverse(Hp)          # Hp^{-1} = M^T M
        for i1 in range(0, d_in, blocksize):
            i2 = min(i1 + blocksize, d_in)
            Err = np.empty((i2 - i1, d_out))
            for i in range(i1, i2):
                d = M[i, i]
                w = WT[i].copy()
                gi = col_group[i]
                q = quantize_col(w, scale[:, gi], zero[:, gi], bits)
                QT[i] = q
                err = (w - q) / d
                Err[i - i1] = err
                WT[i:i2] -= np.outer(M[i, i:i2], err)
                if return_log:
                    err_hist.append(float(np.linalg.norm(err)))
            if i2 < d_in:
                WT[i2:] -= M[i1:i2, i2:].T @ Err

    elif mode == "downdate":
        M = inverse(Hp)
        for i in range(d_in):
            d = M[i, i]
            w = WT[i].copy()
            gi = col_group[i]
            q = quantize_col(w, scale[:, gi], zero[:, gi], bits)
            QT[i] = q
            err = (w - q) / d
            WT[i:] -= np.outer(M[i, i:], err)
            if return_log:
                err_hist.append(float(np.linalg.norm(err)))
            colm = M[:, i].copy()
            M -= np.outer(colm, colm) / M[i, i]
            M[i, :] = 0.0
            M[:, i] = 0.0
    else:
        raise ValueError("unknown mode: %s" % mode)

    Wq = QT.T
    # 还原列序
    inv_perm = np.argsort(perm)
    out = Wq[:, inv_perm]

    log = {
        "mode": mode, "bits": bits, "group_size": g, "blocksize": blocksize,
        "damp": damp, "lam": lam, "n_dead": int(dead.sum()),
        # cond 需要一次 SVD（O(d³)），d_in 大时极其昂贵，仅在需要且维度较小时计算
        "cond_Hd": float(np.linalg.cond(Hd)) if (return_log and Hd.shape[0] <= 1024) else float("nan"),
        "err_norms": err_hist,
    }
    return (out, log) if return_log else out
