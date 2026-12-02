# -*- coding: utf-8 -*-
"""前置检查：环境、依赖、数据通道、数值规模与耗时基准、出图通道。

产出：
  reports/preflight.json   机器可读
  reports/preflight.md     人可读摘要
运行：
  python scripts/preflight.py
"""
import json
import os
import platform
import socket
import subprocess
import sys
import time
import tracemalloc

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.hessian import build_hessian, damp_hessian, cholesky_upper_inverse
from src.gptq_core import gptq_layer
from src.synthetic_data import make_pair
from src.metrics import rel_output_error

REPORT_DIR = os.path.join(ROOT, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)


def env_info():
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cwd": os.getcwd(),
    }
    for mod in ("scipy", "matplotlib", "torch", "transformers", "huggingface_hub", "pandas"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "present")
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = bool(torch.cuda.is_available())
        info["gpu"] = torch.cuda.get_device_name(0) if info["cuda"] else None
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if info["cuda"] else 0
    except Exception:
        info["cuda"] = False
    return info


def net_check():
    res = {}
    for host, port in [("hf-mirror.com", 443), ("pypi.tuna.tsinghua.edu.cn", 443), ("huggingface.co", 443)]:
        t0 = time.time()
        try:
            socket.create_connection((host, port), timeout=5).close()
            res[host] = {"ok": True, "ms": int((time.time() - t0) * 1000)}
        except Exception as e:
            res[host] = {"ok": False, "err": type(e).__name__}
    return res


def run_tests():
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "run_tests.py")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [l for l in p.stdout.strip().splitlines() if l.startswith("通过")]
    return {"returncode": p.returncode, "summary": tail[-1] if tail else "no summary",
            "stdout": p.stdout, "stderr": p.stderr[-2000:] if p.stderr else ""}


def bench_one(d_out, d_in, n, bits=4, group_size=128, blocksize=128, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((d_out, d_in)).astype(dtype)
    X = rng.standard_normal((d_in, n)).astype(dtype)

    tracemalloc.start()
    t0 = time.perf_counter()
    H = build_hessian(X.astype(np.float64))
    t_h = time.perf_counter() - t0

    t0 = time.perf_counter()
    Hd, lam, _ = damp_hessian(H)
    U = cholesky_upper_inverse(Hd)
    t_chol = time.perf_counter() - t0

    t0 = time.perf_counter()
    Wq = gptq_layer(W, H=H, bits=bits, group_size=group_size, blocksize=blocksize)
    t_gptq = time.perf_counter() - t0

    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    err = rel_output_error(W.astype(np.float64), Wq, X.astype(np.float64))
    return {
        "d_out": d_out, "d_in": d_in, "n": n, "bits": bits, "g": group_size,
        "t_H_s": round(t_h, 3), "t_chol_s": round(t_chol, 3), "t_gptq_s": round(t_gptq, 3),
        "peak_mb": round(peak / 2**20, 1), "rel_out_err": float("%.6g" % err),
    }


def bench_scale():
    cases = [(256, 512, 128), (256, 1024, 128), (512, 2048, 128), (256, 4096, 128)]
    out = []
    for d_out, d_in, n in cases:
        print("  bench d_out=%d d_in=%d n=%d ..." % (d_out, d_in, n), flush=True)
        out.append(bench_one(d_out, d_in, n))
    return out


def figure_check():
    """校验中文字体与 PDF 矢量输出通道。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import plots
    plots.setup()
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ax.plot([0, 1, 2], [0.1, 0.4, 0.9], marker="o")
    ax.set_xlabel("量化比特数 $b$")
    ax.set_ylabel("相对输出误差")
    ax.set_title("中文出图检查 · GPTQ")
    path = os.path.join(REPORT_DIR, "preflight_font_check.pdf")
    plots.save(fig, path)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(5)
    return {"pdf": path, "bytes": size, "is_pdf": head == b"%PDF-", "backend": matplotlib.get_backend(),
            "font": plt.rcParams["font.sans-serif"][0]}


def estimate_opt():
    """按单个线性层的实测耗时，外推 OPT-125M / 1.3B 的整模型量化时间。"""
    return {
        "OPT-125M": {"hidden": 768, "ffn": 3072, "layers": 12,
                     "线性层/层": "q,k,v,out: 768×768；fc1: 3072×768；fc2: 768×3072"},
        "OPT-1.3B": {"hidden": 2048, "ffn": 8192, "layers": 24,
                     "线性层/层": "q,k,v,out: 2048×2048；fc1: 8192×2048；fc2: 2048×8192"},
    }


def main():
    t_start = time.time()
    print("[1/5] 环境信息", flush=True)
    env = env_info()
    print("[2/5] 网络与数据通道", flush=True)
    net = net_check()
    print("[3/5] 正确性测试", flush=True)
    tests = run_tests()
    print("      " + tests["summary"], flush=True)
    print("[4/5] 规模-耗时-内存基准", flush=True)
    bench = bench_scale()
    print("[5/5] 出图通道", flush=True)
    fig = figure_check()

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "env": env, "net": net, "tests": {k: v for k, v in tests.items() if k != "stdout"},
        "bench": bench, "figure": fig, "models": estimate_opt(),
        "elapsed_s": round(time.time() - t_start, 1),
    }
    with open(os.path.join(REPORT_DIR, "preflight.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 人可读摘要
    lines = ["# GPTQ 项目前置检查报告", "", "生成时间：%s" % report["timestamp"], "",
             "## 1 环境", ""]
    for k, v in env.items():
        lines.append("- %s: %s" % (k, v))
    lines += ["", "## 2 网络", ""]
    for k, v in net.items():
        lines.append("- %s: %s" % (k, v))
    lines += ["", "## 3 正确性测试", "", "- %s（returncode=%s）" % (tests["summary"], tests["returncode"]),
              "", "## 4 规模基准", "",
              "| d_out | d_in | n | H 构造(s) | Cholesky(s) | GPTQ(s) | 峰值内存(MB) | 相对输出误差 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in bench:
        lines.append("| %d | %d | %d | %.3f | %.3f | %.3f | %.1f | %.4g |" % (
            b["d_out"], b["d_in"], b["n"], b["t_H_s"], b["t_chol_s"], b["t_gptq_s"],
            b["peak_mb"], b["rel_out_err"]))
    lines += ["", "## 5 出图", "", "- %s（%d 字节，PDF 头=%s，字体=%s）" % (
        fig["pdf"], fig["bytes"], fig["is_pdf"], fig["font"])]
    with open(os.path.join(REPORT_DIR, "preflight.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n完成，用时 %.1f s；报告：%s" % (report["elapsed_s"], os.path.join(REPORT_DIR, "preflight.md")))
    return 0 if tests["returncode"] == 0 and fig["is_pdf"] else 1


if __name__ == "__main__":
    sys.exit(main())
