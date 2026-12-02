# Third-party code

## `gptq_official/`

官方实现，取自 **[IST-DASLab/gptq](https://github.com/IST-DASLab/gptq)**（main 分支，
2026-11-22 取回），包含三个文件：

| 文件 | 用途 |
|---|---|
| `gptq.py` | 逐列量化与误差补偿主循环 |
| `quant.py` | 量化网格与分组 |
| `opt.py` | OPT 模型的逐层量化入口 |

**版权与许可**：以上代码版权归原作者（Elias Frantar、Saleh Ashkboos、Torsten Hoefler、
Dan Alistarh）所有，按 **Apache License 2.0** 发布。本仓库仅原样存放，未作修改。

**用途**：仅用于对照实验（报告 6.7 节、表 6-8 的"官方实现，同一份校准数据"一行），
用于确认本仓库自研实现与官方实现在同一数据上的差异来源。本仓库的正式结果**全部由
`code/src/` 下的自研 NumPy 实现产出**，不依赖本目录。

**调用位置**：

- `code/run_opt.py`（`--backend official`）
- `code/scripts/run_official_gptq.py`
- `code/scripts/compare_layer_by_layer.py`、`compare_grid.py`、`locate_divergence.py`、`diagnose_dead_cols.py`

若不需要复现对照实验，可直接删除本目录，其余代码不受影响（上述脚本会因缺少模块而跳过对照）。
