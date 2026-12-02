# -*- coding: utf-8 -*-
"""T1–T8 正确性测试（不依赖 pytest，直接运行）。

用法：
    python tests/run_tests.py
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.quantizer import make_grid, uniform_quantize, quantize_col, bits_per_weight
from src.hessian import build_hessian, damp_hessian, cholesky_upper_inverse, inverse, is_psd
from src.gptq_core import gptq_layer
from src.baselines import rtn_layer
from src.metrics import rel_output_error, rel_weight_error, uniform_grid_fraction
from src.synthetic_data import make_pair

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print("%-58s %s  %s" % (name, "PASS" if ok else "FAIL", detail))
    return ok


def t1_grid_legality():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((16, 32))
    ok = True
    detail = []
    for bits in (8, 4, 3, 2):
        for g in (-1, 8):
            Wq = uniform_quantize(W, bits, g)
            sc, zr, gg = make_grid(W, bits, g)
            frac = uniform_grid_fraction(Wq, np.repeat(sc, gg, axis=1)[:, :W.shape[1]],
                                         np.repeat(zr, gg, axis=1)[:, :W.shape[1]], bits)
            ok &= frac < 1e-9
            detail.append("b%d/g%d:%.0e" % (bits, g, frac))
    return check("T1 反量化值落在量化网格上", ok, " ".join(detail))


def t2_roundtrip_bound():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((8, 64))
    sc, zr, g = make_grid(W, 4, -1)
    Wq = uniform_quantize(W, 4, -1)
    err = np.max(np.abs(W - Wq) / np.repeat(sc, g, axis=1)[:, :W.shape[1]])
    return check("T2 4-bit 舍入误差 ≤ 0.5 个量化步长", err <= 0.5 + 1e-12, "max err/scale = %.4f" % err)


def t3_hessian_psd():
    W, X = make_pair(32, 64, 128, "corr", seed=2)
    H = build_hessian(X)
    sym = np.max(np.abs(H - H.T))
    psd = is_psd(H)
    rank = np.linalg.matrix_rank(H)
    ok = sym < 1e-10 and psd and rank <= min(X.shape)
    return check("T3 H=2XXᵀ 对称、半正定、rank ≤ min(d_in,n)", ok,
                 "asym=%.1e psd=%s rank=%d" % (sym, psd, rank))


def t4_damped_positive_definite():
    ok, detail = True, []
    for n, d in [(16, 64), (64, 64), (256, 512)]:
        W, X = make_pair(32, d, n, "iid", seed=3)
        H = build_hessian(X)
        Hd, lam, _ = damp_hessian(H, 0.01)
        U = cholesky_upper_inverse(Hd)
        recon = U.T @ U
        err = np.max(np.abs(recon - np.linalg.inv(Hd)))
        ok &= (np.linalg.eigvalsh(Hd).min() > 0) and err < 1e-8
        detail.append("d%d/n%d:minEV=%.2e,|UᵀU-H⁻¹|=%.1e" % (d, n, np.linalg.eigvalsh(Hd).min(), err))
    return check("T4 阻尼后正定，且 H⁻¹=UᵀU 成立", ok, "; ".join(detail))


def t5_single_step_formula():
    """手工 2×2：H=[[2,1],[1,2]]，w=[1.3,0.4]，步长 1 的量化 => δ=0.3。
    期望 Δw0 = -0.3，Δw1 = +0.15（补偿到自由坐标）。
    """
    H = np.array([[2.0, 1.0], [1.0, 2.0]])
    Hinv = inverse(H)
    dq = Hinv[0, 0]
    delta = 0.3
    step = -(delta / dq) * Hinv[:, 0]
    ok = abs(step[0] + 0.3) < 1e-12 and abs(step[1] - 0.15) < 1e-12
    return check("T5 单坐标补偿闭式解（2×2 手算）", ok,
                 "Δw=(%.4f, %.4f) 期望 (-0.3, 0.15)" % (step[0], step[1]))


def t6_chol_vs_downdate():
    ok, detail = True, []
    for seed in range(3):
        W, X = make_pair(24, 48, 96, "corr", seed=10 + seed)
        for bits in (4, 3):
            a = gptq_layer(W, X=X, bits=bits, group_size=-1, mode="chol")
            b = gptq_layer(W, X=X, bits=bits, group_size=-1, mode="downdate")
            diff = np.max(np.abs(a - b))
            ok &= diff < 1e-9
            detail.append("s%d/b%d:%.1e" % (seed, bits, diff))
    return check("T6 Cholesky 分块版 == OBS 秩一降级版", ok, " ".join(detail))


def t7_gptq_beats_rtn():
    ok, detail, worse = True, [], 0
    for seed in range(10):
        W, X = make_pair(32, 64, 128, "corr", seed=100 + seed)
        for bits in (4, 3):
            r = rel_output_error(W, rtn_layer(W, bits), X)
            q = rel_output_error(W, gptq_layer(W, X=X, bits=bits, group_size=-1), X)
            if q > r + 1e-12:
                worse += 1
            ok &= q <= r + 1e-12
            detail.append("s%d/b%d:RTN=%.4f,GPTQ=%.4f" % (seed, bits, r, q))
    return check("T7 同 bit 下 GPTQ 输出误差 ≤ RTN（20 组）", ok,
                 "反例数=%d；样例 %s" % (worse, detail[0]))


def t8_block_invariance():
    W, X = make_pair(32, 256, 128, "corr", seed=7)
    a = gptq_layer(W, X=X, bits=4, group_size=32, blocksize=8)
    b = gptq_layer(W, X=X, bits=4, group_size=32, blocksize=4096)
    diff = np.max(np.abs(a - b))
    return check("T8 惰性分块(B=8) == 不分块", diff < 1e-9, "max|ΔŴ| = %.2e" % diff)


def t9_act_order_runs():
    W, X = make_pair(16, 32, 64, "corr", seed=9)
    q0 = gptq_layer(W, X=X, bits=4, group_size=-1, act_order=False)
    q1 = gptq_layer(W, X=X, bits=4, group_size=-1, act_order=True)
    e0 = rel_output_error(W, q0, X)
    e1 = rel_output_error(W, q1, X)
    ok = np.isfinite(e1) and e1 <= e0 * 1.5
    return check("T9 act-order 分支可运行且误差同量级", ok, "fixed=%.4f, act=%.4f" % (e0, e1))


def main():
    print("=" * 86)
    print("GPTQ 正确性测试（float64，随机种子固定）")
    print("=" * 86)
    t1_grid_legality()
    t2_roundtrip_bound()
    t3_hessian_psd()
    t4_damped_positive_definite()
    t5_single_step_formula()
    t6_chol_vs_downdate()
    t7_gptq_beats_rtn()
    t8_block_invariance()
    t9_act_order_runs()
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print("-" * 86)
    print("通过 %d / %d" % (n_pass, len(RESULTS)))
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
