# -*- coding: utf-8 -*-
"""从 results/*.csv 汇总三张尚未进报告的表，输出 Markdown 片段。

- 表 6-1：E1 合成数据（3 种输入结构 × 4 比特 × 2 方法，5 个种子均值）
- 表 6-2：真实层逐层明细（6 层 × 2 比特 × 2 方法，g=128）
- 表 6-8：3-bit 差距排查的消融结果
"""
import csv
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(xs):
    return sum(xs) / len(xs)


def t_e1():
    rows = load("e1_raw.csv")
    kinds = [("iid", "独立高斯"), ("corr", "强相关"), ("lowrank", "低秩")]
    out = []
    for b in (8, 4, 3, 2):
        for k, cn in kinds:
            r = [float(x["rel_out"]) for x in rows
                 if x["x_kind"] == k and int(x["bits"]) == b and x["method"] == "RTN"]
            g = [float(x["rel_out"]) for x in rows
                 if x["x_kind"] == k and int(x["bits"]) == b and x["method"] == "GPTQ"]
            out.append("| %d | %s | %.4f | %.4f | %+.0f%% |"
                       % (b, cn, mean(r), mean(g), 100 * (mean(g) / mean(r) - 1)))
    return out


def t_layers():
    rows = load("layers_main.csv")
    layers = sorted({r["layer"] for r in rows})
    short = {
        "q_proj": "自注意力 q", "k_proj": "自注意力 k",
        "v_proj": "自注意力 v", "out_proj": "自注意力 out",
        "fc1": "前馈 fc1", "fc2": "前馈 fc2",
    }
    out = []
    for lay in layers:
        sub = [r for r in rows if r["layer"] == lay]
        cond = float(sub[0]["cond"])
        tag = "L%s %s" % (lay.split(".")[3], short.get(lay.rsplit(".", 1)[-1], lay.rsplit(".", 1)[-1]))
        cells = []
        for b in (4, 3):
            r = [float(x["rel_out"]) for x in sub
                 if int(x["bits"]) == b and x["method"] == "RTN" and int(x["group_size"]) == 128][0]
            g = [float(x["rel_out"]) for x in sub
                 if int(x["bits"]) == b and x["method"] == "GPTQ" and int(x["group_size"]) == 128][0]
            cells += [r, g, 100 * (1 - g / r)]
        out.append("| %s | %.1e | %.4f | %.4f | %.0f%% | %.4f | %.4f | %.0f%% |"
                   % (tag, cond, cells[0], cells[1], cells[2], cells[3], cells[4], cells[5]))
    return out


ABL = [
    ("基线：fp64、逐 block 顺序传播", "85.71", "正式口径"),
    ("启用 act-order（按激活幅值排序）", "115.30", "变差，排除"),
    ("改为非顺序量化（各层用全精度激活）", "106.67", "变差，说明顺序传播正确"),
    ("改用 fp32 数值路径", "89.98", "变差"),
    ("激活加 1e−7 相对扰动", "87.5", "稳定，非混沌"),
    ("激活加 1e−4 相对扰动", "89.4", "稳定"),
    ("激活加 1e−3 相对扰动", "87.5", "稳定"),
    ("官方实现，同一份校准数据", "57.93", "距论文 53.85 仅 7.6%"),
]


def main():
    lines = ["<!-- E1_SYNTH -->", "| 比特 | 输入结构 | RTN | GPTQ | GPTQ 相对 RTN |",
             "|---:|---|---:|---:|---:|"] + t_e1() + ["<!-- /E1_SYNTH -->"]
    lines += ["<!-- LAYERS -->",
              "| 层 | cond(H) | 4-bit RTN | 4-bit GPTQ | 降幅 | 3-bit RTN | 3-bit GPTQ | 降幅 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"] + t_layers() + ["<!-- /LAYERS -->"]
    lines += ["<!-- ABL -->", "| 变体（125M、3-bit、per-row） | 困惑度 | 判断 |", "|---|---:|---|"]
    lines += ["| %s | %s | %s |" % (a, b, c) for a, b, c in ABL] + ["<!-- /ABL -->"]
    out = os.path.join(RES, "tables_for_report.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
