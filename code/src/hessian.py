# -*- coding: utf-8 -*-
"""Gram / Hessian 矩阵：构造、阻尼、Cholesky、条件数。

论文定义 H = 2 X X^T（对 ||WX - WqX||^2 关于 Wq 求二阶导所得，系数 2 来自平方项）。
阻尼：H_d = H + lambda I，lambda = damp * mean(diag(H))，论文取 damp = 1%。
"""
import numpy as np


def build_hessian(X, factor=2.0):
    """X: (d_in, n) -> H: (d_in, d_in) = factor * X X^T"""
    X = np.asarray(X, dtype=np.float64)
    return factor * (X @ X.T)


def damp_hessian(H, damp=0.01):
    """加阻尼并返回 (H_d, lambda)。对角线为零（该输入维从未激活）时按官方做法置 1。

    约定：damp = 0 表示**完全不加阻尼**，此时若 H 秩亏，Cholesky 会抛出 LinAlgError，
    这一行为被 E3 用来统计"阻尼是否必要"。
    """
    H = np.array(H, dtype=np.float64, copy=True)
    d = H.shape[0]
    diag = np.diag(H).copy()
    dead = diag == 0
    if dead.any():
        H[dead, dead] = 1.0
        diag[dead] = 1.0
    lam = float(damp) * float(diag.mean())
    if lam > 0:
        H[np.diag_indices(d)] += lam
    return H, lam, dead


def inverse(H):
    return np.linalg.inv(H)


def cholesky_upper_inverse(H, use_torch=None):
    """返回 U（上三角），满足 H^{-1} = U^T U。

    注意：H = L Lᵀ 时 L^{-1} 是**下**三角，不能直接当 U 用（这一点由 T6 守住）。
    正确做法是先解出 H^{-1}，再对其做上三角 Cholesky。

    大矩阵（d_in ≥ 1024）默认走 GPU 的 cuSOLVER：三个 O(d³) 运算在 CPU 上要一分多钟，
    在 GPU 上只要几秒。数值路径不变，只是换了执行设备。
    """
    d = H.shape[0]
    if use_torch is None:
        use_torch = d >= 1024
    if use_torch:
        try:
            import torch
            if torch.cuda.is_available():
                t = torch.from_numpy(np.ascontiguousarray(H)).cuda()
                L = torch.linalg.cholesky(t)
                Hinv = torch.cholesky_inverse(L)
                U = torch.linalg.cholesky(Hinv, upper=True)
                return U.cpu().numpy().astype(np.float64)
        except Exception:
            pass
    from scipy.linalg import cho_factor, cho_solve
    c = cho_factor(H, lower=True, check_finite=False)
    Hinv = cho_solve(c, np.eye(d), check_finite=False)
    return np.linalg.cholesky(Hinv).T


def condition_number(H):
    ev = np.linalg.eigvalsh(H)
    ev = np.abs(ev)
    ev = ev[ev > 0]
    if ev.size == 0:
        return np.inf
    return float(ev.max() / ev.min())


def is_psd(H, tol=1e-10):
    ev = np.linalg.eigvalsh(H)
    return bool(ev.min() > -tol)
