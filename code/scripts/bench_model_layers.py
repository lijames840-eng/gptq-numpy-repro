# -*- coding: utf-8 -*-
"""按真实模型的层形状做单层基准，用于外推整模型量化耗时。"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.preflight import bench_one  # noqa: E402

CASES = [
    ("OPT-125M  attn q_proj", 768, 768),
    ("OPT-125M  fc1", 3072, 768),
    ("OPT-1.3B  attn q_proj", 2048, 2048),
    ("OPT-1.3B  fc1", 8192, 2048),
]

if __name__ == "__main__":
    res = []
    for name, d_out, d_in in CASES:
        print("%-22s d_out=%5d d_in=%5d ..." % (name, d_out, d_in), flush=True)
        r = bench_one(d_out, d_in, 128, bits=4, group_size=128)
        r["name"] = name
        res.append(r)
        print("   GPTQ %.1f s | H %.2f s | chol %.2f s | peak %.0f MB | err %.4f"
              % (r["t_gptq_s"], r["t_H_s"], r["t_chol_s"], r["peak_mb"], r["rel_out_err"]), flush=True)

    # 外推：OPT-125M = 12 层 × (4×attn + 2×fc)；OPT-1.3B = 24 层 × (4×attn + 2×fc)
    a125, f125 = res[0]["t_gptq_s"], res[1]["t_gptq_s"]
    a13, f13 = res[2]["t_gptq_s"], res[3]["t_gptq_s"]
    t125 = 12 * (4 * a125 + 2 * f125) / 60
    t13 = 24 * (4 * a13 + 2 * f13) / 60
    print("\n外推（单次量化，n=128 校准样本）：")
    print("  OPT-125M 约 %.1f 分钟" % t125)
    print("  OPT-1.3B 约 %.1f 分钟" % t13)
