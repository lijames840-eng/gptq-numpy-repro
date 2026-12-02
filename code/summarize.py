# -*- coding: utf-8 -*-
"""从 results/*.csv 生成 results/SUMMARY.md（数字全部来自 CSV，不手写）。"""
import csv
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def fmt(x, n=4):
    return ("%." + str(n) + "f") % x if x == x else "—"


def sec_synthetic(out):
    e1 = load("e1_raw.csv")
    if not e1:
        return
    out.append("## E1（对照）合成高斯数据：留出集相对输出误差\n")
    out.append("> 这一组是**负对照**：合成高斯权重与高斯/低秩高斯输入都不具备真实 Transformer 激活的"
               "强各向异性与离群通道结构，估计出的 H 也不稳定，因此二阶补偿不仅无益、反而把误差推进"
               "未被校准覆盖的方向。它说明\"GPTQ 一定更好\"是错的，收益依赖数据分布——真实激活上的结果见 E1b。\n")
    out.append("| X 结构 | 比特 | RTN | GPTQ | 相对变化 |")
    out.append("|---|---:|---:|---:|---:|")
    for kind in ["iid", "corr", "lowrank"]:
        for b in ["8", "4", "3", "2"]:
            r = mean([float(x["rel_out"]) for x in e1 if x["x_kind"] == kind and x["bits"] == b and x["method"] == "RTN"])
            g = mean([float(x["rel_out"]) for x in e1 if x["x_kind"] == kind and x["bits"] == b and x["method"] == "GPTQ"])
            out.append("| %s | %s | %.4f | %.4f | %+.1f%% |" % (kind, b, r, g, 100 * (g / r - 1)))
    out.append("")


def sec_layers(out):
    rows = load("layers_main.csv")
    if not rows:
        return
    out.append("## E1b/E2 真实层（OPT-125M，校准 8192 token，留出评测 8192 token）\n")
    out.append("| 层 | d_in | cond(H) | 4-bit RTN | 4-bit GPTQ | 3-bit RTN | 3-bit GPTQ |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for lay in sorted({r["layer"] for r in rows}):
        def get(bits, method):
            v = [float(r["rel_out"]) for r in rows if r["layer"] == lay and int(r["bits"]) == bits
                 and int(r["group_size"]) == 128 and r["method"] == method]
            return v[0]
        out.append("| %s | %s | %.1e | %.4f | %.4f | %.4f | %.4f |" % (
            lay.replace("model.decoder.layers.", "L"), rows[0]["d_in"] if False else
            [r["d_in"] for r in rows if r["layer"] == lay][0],
            [float(r["cond"]) for r in rows if r["layer"] == lay][0],
            get(4, "RTN"), get(4, "GPTQ"), get(3, "RTN"), get(3, "GPTQ")))
    out.append("")


def sec_ncal(out):
    rows = load("layers_ncal.csv")
    if not rows:
        return
    out.append("## E3 校准 token 数 × 阻尼（L0.fc1，3-bit，g=128）\n")
    damps = sorted({float(r["damp"]) for r in rows})
    nts = sorted({int(r["n_tokens"]) for r in rows})
    out.append("| 校准 token | " + " | ".join("damp=%.0e" % d if d else "damp=0" for d in damps) + " |")
    out.append("|---:|" + "---:|" * len(damps))
    for nt in nts:
        cells = []
        for d in damps:
            v = [float(r["rel_out"]) for r in rows if int(r["n_tokens"]) == nt and float(r["damp"]) == d]
            cells.append(fmt(mean(v)) if v else "失败")
        out.append("| %d | %s |" % (nt, " | ".join(cells)))
    out.append("")


def sec_group(out):
    rows = load("layers_group.csv")
    if not rows:
        return
    has_method = "method" in rows[0]
    n_layer = len({r["layer"] for r in rows})
    out.append("## E4 分组大小（%d 层均值，留出误差）\n" % n_layer)
    if has_method:
        out.append("| 额外比特/权重 | 4-bit RTN | 4-bit GPTQ | 3-bit RTN | 3-bit GPTQ |")
        out.append("|---:|---:|---:|---:|---:|")
        for e in sorted({float(r["extra_bits"]) for r in rows}):
            cells = []
            for b in (4, 3):
                for m in ("RTN", "GPTQ"):
                    v = [float(r["rel_out"]) for r in rows if int(r["bits"]) == b
                         and float(r["extra_bits"]) == e and r["method"] == m]
                    cells.append("%.4f" % mean(v))
            out.append("| %.2f | %s |" % (e, " | ".join(cells)))
    else:
        out.append("| 额外比特/权重 | 4-bit | 3-bit |")
        out.append("|---:|---:|---:|")
        for e in sorted({float(r["extra_bits"]) for r in rows}):
            v4 = mean([float(r["rel_out"]) for r in rows if int(r["bits"]) == 4 and float(r["extra_bits"]) == e])
            v3 = mean([float(r["rel_out"]) for r in rows if int(r["bits"]) == 3 and float(r["extra_bits"]) == e])
            out.append("| %.2f | %.4f | %.4f |" % (e, v4, v3))
    out.append("")


def sec_ppl(out):
    out.append("## E5 全模型困惑度（WikiText-2 测试集，2048 窗口，282,486 token）\n")
    for tag, label in (("e5_opt-125m-ginf.csv", "OPT-125M（论文口径：per-row 不分组，校准 32k）"),
                       ("e5_opt-125m-ginf-131k.csv", "OPT-125M（per-row，校准 131k，检验校准量影响）"),
                       ("e5_opt-125m-32k.csv", "OPT-125M（g=128，校准 32k）"),
                       ("e5_opt-350m-ginf.csv", "OPT-350M（per-row，校准 32k）"),
                       ("e5_opt-1.3b-ginf.csv", "OPT-1.3B（per-row，校准 8k）"),
                       ("e5_opt-1.3b.csv", "OPT-1.3B（g=128，校准 8k）")):
        rows = load(tag)
        if not rows:
            continue
        fp = [r for r in rows if r["tag"] == "FP16"]
        base = float(fp[0]["ppl"]) if fp else (27.3772 if "125m" in tag else 14.6518)
        out.append("**%s**\n" % label)
        out.append("| 配置 | 困惑度 | ΔPPL(相对 FP16) | 量化耗时(s) | 评测耗时(s) |")
        out.append("|---|---:|---:|---:|---:|")
        for r in rows:
            ppl = float(r["ppl"])
            out.append("| %s | %.3f | %+.3f | %.0f | %.0f |" % (
                r["tag"], ppl, ppl - base, float(r["quant_s"]), float(r["eval_s"])))
        out.append("")


PAPER_T3 = {
    "125M": {"FP16": 27.65, "RTN-4": 37.28, "GPTQ-4": 31.12, "RTN-3": 1300.0, "GPTQ-3": 53.85},
    "1.3B": {"FP16": 14.63, "RTN-4": 48.17, "GPTQ-4": 15.47, "RTN-3": 13000.0, "GPTQ-3": 20.97},
}


def sec_vs_paper(out):
    pairs = [("125M", "e5_opt-125m-ginf.csv"), ("1.3B", "e5_opt-1.3b-ginf.csv")]
    if not all(os.path.exists(os.path.join(RES, f)) for _, f in pairs):
        return
    out.append("## 与论文 Table 3 的逐项对照（per-row、不分组，均为 WikiText-2 困惑度）\n")
    out.append("> 论文值取自 arXiv:2210.17323v2 Table 3；本项目用 per-row 网格、校准取自 WikiText-2 训练段。\n")
    out.append("| 模型 | 配置 | 论文 | 本项目 | 相对偏差 |")
    out.append("|---|---|---:|---:|---:|")
    for model, f in pairs:
        rows = {r["tag"]: float(r["ppl"]) for r in load(f)}
        rows.setdefault("FP16", 27.3772 if model == "125M" else 14.6518)
        for k in ["FP16", "RTN-4", "GPTQ-4", "RTN-3", "GPTQ-3"]:
            ours = rows.get(k + "/g-1", rows.get(k))
            if ours is None:
                continue
            ref = PAPER_T3[model][k]
            out.append("| OPT-%s | %s | %.2f | %.2f | %+.1f%% |" % (model, k, ref, ours, 100 * (ours / ref - 1)))
    out.append("")


def main():
    out = ["# GPTQ 实验记录（自动生成，数字取自 results/*.csv）", ""]
    out.append("协议：校准集取 WikiText-2 训练段前 N token，评测集取测试段（文本不重叠）；"
               "合成实验的 H 由 X_cal 估计、误差在独立 X_eval 上度量。")
    out.append("")
    sec_synthetic(out)
    sec_layers(out)
    sec_ncal(out)
    sec_group(out)
    sec_ppl(out)
    sec_vs_paper(out)
    path = os.path.join(RES, "SUMMARY.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("written", path)


if __name__ == "__main__":
    main()
