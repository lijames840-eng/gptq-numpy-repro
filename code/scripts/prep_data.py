# -*- coding: utf-8 -*-
"""下载 WikiText-2 并转成本地纯文本（PPL 评测语料）。"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

FILES = {
    "train": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
    "test": "wikitext-2-raw-v1/test-00000-of-00001.parquet",
}


def main():
    for split, fn in FILES.items():
        p = hf_hub_download("Salesforce/wikitext", fn, repo_type="dataset")
        tbl = pq.read_table(p)
        text = "\n".join(tbl.column("text").to_pylist())
        out = os.path.join(DATA, "wikitext2_%s.txt" % split)
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print("%-5s %8d chars -> %s" % (split, len(text), out))


if __name__ == "__main__":
    main()
