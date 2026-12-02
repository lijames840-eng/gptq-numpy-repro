# -*- coding: utf-8 -*-
"""PPL 通道冒烟测试：WikiText-2 上测困惑度、显存与吞吐。

用法：
    python scripts/ppl_smoke.py [模型目录] [fp16|fp32] [batch]
参考：OPT-125M 在 WikiText-2 上 PPL ≈ 27–28（论文/社区口径）。
"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.model_utils import load_model, token_windows, perplexity

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OPT_125M_PATH", "hf_models/opt-125m")
DTYPE = (sys.argv[2] if len(sys.argv) > 2 else "fp16").lower()
BS = int(sys.argv[3]) if len(sys.argv) > 3 else 1


def main():
    text = open(os.path.join(ROOT, "data", "wikitext2_test.txt"), encoding="utf-8").read()
    dtype = torch.float16 if DTYPE == "fp16" else torch.float32
    model, tok = load_model(MODEL_DIR, dtype, "cuda")
    wins = token_windows(text, tok, 2048)
    print("model=%s dtype=%s batch=%d windows=%d tokens=%d"
          % (os.path.basename(MODEL_DIR), DTYPE, BS, wins.shape[0], wins.numel()))

    batches = [wins[i:i + BS] for i in range(0, wins.shape[0], BS)]
    torch.cuda.reset_peak_memory_stats()
    ppl, n_tok, dt = perplexity(model, batches, "cuda")
    mem = torch.cuda.max_memory_allocated() / 2**30
    print("PPL = %.3f | %d tokens | %.1f s | %.0f tok/s | peak %.2f GB"
          % (ppl, n_tok, dt, n_tok / dt, mem))


if __name__ == "__main__":
    main()
