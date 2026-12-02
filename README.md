# GPTQ 复现：二阶信息驱动的后训练量化

> 对 ICLR 2023 论文 *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* 的独立复现。
> 用 NumPy 从零实现逐列量化与误差补偿，在 OPT-125M / 350M / 1.3B 上验证困惑度，
> 并如实记录一个**未消除**的数值差距及其定位过程。

[![tests](https://github.com/lijames840-eng/gptq-numpy-repro/actions/workflows/tests.yml/badge.svg)](https://github.com/lijames840-eng/gptq-numpy-repro/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.9%2B-blue)](#环境)
[![report](https://img.shields.io/badge/report-PDF%2043p-informational)](report/GPTQ_technical_report.pdf)

---

## 这个仓库解决什么

把训练好的大模型权重压到 3–4 比特，**不重新训练**，模型还能正常用。GPTQ 的做法不是"更聪明的舍入"，而是换掉目标：

- 逐元素舍入（RTN）最小化 `‖W − Ŵ‖`，对所有列一视同仁；
- GPTQ 最小化**层输出** `‖WX − ŴX‖`，用校准输入构造 Gram 矩阵 `H = 2XXᵀ`，逐列量化，把每列误差按 `H⁻¹` 的结构**补偿给尚未量化的列**。

本项目把这个算法完整实现了一遍，重点回答三个问题：**推导对不对**、**实现对不对**、**和论文差在哪**。

## 关键结果

### 逐层误差（OPT-125M 六个真实层，g = 128）

（下表为 g = 128 口径；不分组口径的均值降幅为 28.6% / 28.4%）

| 比特 | RTN 均值 | GPTQ 均值 | 降幅 |
|---|---|---|---|
| 4-bit | 0.0635 | 0.0472 | **25.7%** |
| 3-bit | 0.1326 | 0.0960 | **27.6%** |

48 组（6 层 × 4 比特 × {g=128, 不分组}）中 **无一反例**，单层降幅 **8.7%–38.5%**（g=128 口径为 8.7%–36.9%，最大值出现在不分组 3-bit 的 L0.fc2）。

### 全模型困惑度（WikiText-2 测试段，per-row）

| 模型 | FP16 | RTN-4 | GPTQ-4 | RTN-3 | GPTQ-3 |
|---|---|---|---|---|---|
| OPT-125M | 27.38 | 37.03 | **32.33** | 1276.8 | **85.71** |
| OPT-350M | 21.88 | 26.49 | **24.96** | 84.01 | **43.22** |
| OPT-1.3B | 14.65 | 49.95 | **16.54** | 13011.2 | **44.23** |

3-bit 是分水岭：RTN 彻底崩溃，GPTQ 仍可用，且相对退化倍数不随规模恶化（3.13× vs 3.02×）。

![逐层误差降幅](report/fig02b_layer_gain.png)

*OPT-125M 六个真实层上 GPTQ 相对 RTN 的误差降幅（横轴括号内为该层 H 的条件数数量级）。*

### 与论文 Table 3 的差距（如实报告）

FP16 与 RTN 两支的偏差在 **0.1%–3.7%** 内，说明评测链路正确；但 GPTQ-3 偏高 **59%–111%**。

定位过程（见报告 6.7 节与 `results/` 的消融表）：

| 变体（125M、3-bit、per-row） | 困惑度 | 判断 |
|---|---|---|
| 基线：fp64、逐 block 顺序传播 | 85.71 | 正式口径 |
| 启用 act-order（按激活幅值排序） | 115.30 | 变差，排除"少开开关" |
| 改为非顺序量化 | 106.67 | 变差，说明顺序传播本身正确 |
| 改用 fp32 算术 | 89.98 | 变差 |
| 激活加 10⁻⁷ / 10⁻⁴ / 10⁻³ 扰动 | 87.5 / 89.4 / 87.5 | 稳定，排除混沌 |
| **官方实现，同一份校准数据** | **57.93** | 距论文 53.85 仅 7.6% |

![与论文对照](report/fig10_vs_paper.png)

*论文 Table 3 与本仓库实测的逐模型对照（对数纵轴）：FP16 与 RTN 两支贴合，GPTQ-3 一支明显右移。*

结论：差距来自**补偿序列对浮点路径的敏感性**（条件数 10⁶–10⁷ 的 `H` 上，fp32 与 fp64 的 10⁻⁴ 差异被逐列外积放大），不是公式错误，也不是数据差异。这一负面结果本身是对低位宽量化数值稳定性的一个观察。

## 仓库结构

```
.
├── code/                      NumPy 实现与实验脚本
│   ├── src/                   gptq_core / hessian / quantizer / metrics / plots
│   ├── tests/run_tests.py     9 项性质测试（无需 pytest，约 5 秒）
│   ├── scripts/               数据准备、冒烟测试、诊断与对照脚本
│   ├── results/               *.csv、SUMMARY.md、tables_for_report.md
│   ├── figures/               14 张实验图（PDF + SVG 矢量，由代码生成）
│   └── third_party/           官方实现（Apache-2.0，仅作对照，见其 README）
├── report_src/                技术报告 LaTeX 源码
│   ├── main.tex / sections/   43 页，16 个编号公式，附录 A–D
│   └── figures/               报告用矢量图
├── report/
│   ├── GPTQ_technical_report.pdf   43 页技术报告
│   └── *.png                        三张关键图（便于在 README 中直接引用）
└── docs/
    └── 答辩预设问答.md              17 个高频问题与参考答法
```

## 快速开始

```bash
git clone https://github.com/lijames840-eng/gptq-numpy-repro.git
cd gptq-numpy-repro/code

# 只跑测试（纯 CPU，约 200 MB）
pip install -r requirements-core.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 跑真实模型（额外装 PyTorch / Transformers）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
# CUDA 用户请单独装 torch：pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
```

**1. 只跑正确性测试（不需要模型、不需要 GPU，约 5 秒）**

```bash
python tests/run_tests.py
# 预期：通过 9 / 9
```

九项测试覆盖：网格合法性、`H` 的半正定与秩、阻尼后正定性、`H⁻¹ = UᵀU` 重构、单坐标补偿闭式解（2×2 手算）、Cholesky 与逐次降级的等价性、同比特下 GPTQ ≤ RTN、惰性分块与不分块的等价性、act-order 分支。

**2. 真实模型实验（需要下载 OPT，约 6 GB 显存）**

```bash
# Windows PowerShell / CMD
set HF_ENDPOINT=https://hf-mirror.com
set OPT_125M_PATH=D:\hf_models\opt-125m        # 换成你的本地模型目录

python scripts/prep_data.py                    # 下载 WikiText-2（约 12 MB）
python run_layers.py                           # 六个真实层，约 2 分钟
python run_opt.py --model %OPT_125M_PATH% --tag opt-125m --tokens 32768 \
       --configs "fp16,rtn4,gptq4,rtn3,gptq3" --groups -1
python make_figures.py                         # 从 results/*.csv 重绘全部图
```

Linux / macOS 用 `export` 替代 `set`，路径用正斜杠。

## 环境

| 项 | 版本 |
|---|---|
| OS | Windows 11 |
| Python | 3.9.25 |
| NumPy / SciPy / Matplotlib | 1.24.4 / 1.11.4 / 3.7.5 |
| PyTorch | 2.0.1+cu118（仅真实模型前向用） |
| GPU | RTX 3060 Laptop 6 GB |

量化核心只依赖 NumPy；PyTorch 与 Transformers 只用于加载 OPT 权重、采集激活和算困惑度。

## 验证

除 9 项性质测试外，还有三道独立校验（详见报告附录 C）：

| 编号 | 对象 | 方法 | 结果 |
|---|---|---|---|
| V1 | 题录与会址 | arXiv + OpenReview + DBLP 三源交叉 | 一致 |
| V2 | `H` 的系数 2 | 对 `Ŵ` 求 Hessian 独立推导 | 一致 |
| V3 | OBS 补偿式 | 拉格朗日推导 + 2×2 手算 + 单元测试 | 一致 |
| V4 | Cholesky 与秩一降级 | 两套实现互证 + 逐层对拍 | 差 0.0，已修正一处下标错误 |
| V5 | 逐 block 流水线 | 用缓存输入复算 4 个 block | 最大差 0.00×10⁰ |
| V6 | 8-bit 无损性 | 量化困惑度 vs FP16 | 27.368 vs 27.377 |
| V7 | 与论文的数值差距 | 官方实现同数据复跑 + 六组消融 | 未消除，已定位 |

## 边界与已知局限

1. **规模到 1.3B**：能验证趋势，不能验证 175B 的规模律。
2. **只压权重**：激活保持 FP16，不覆盖 W8A8。
3. **校准数据**：用 WikiText-2 而非论文的 C4，绝对数值会偏高。
4. **3-bit 差距未消除**：已定位到浮点路径，但"定位"不等于"对齐"。
5. **不报告加速比**：未实现 CUDA 量化内核。

## 代码生成图

`code/figures/` 下 14 张图全部由 `run_synthetic.py` / `make_figures.py` / `make_fig01.py` 生成，同时输出 PDF 与 SVG 矢量。报告里没有一张截图或位图。

## 引用

```bibtex
@inproceedings{frantar2023gptq,
  title     = {GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers},
  author    = {Frantar, Elias and Ashkboos, Saleh and Hoefler, Torsten and Alistarh, Dan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2210.17323},
  archivePrefix = {arXiv}
}
```

## 致谢与来源

- 原始论文与官方实现：[IST-DASLab/gptq](https://github.com/IST-DASLab/gptq)（其 `gptq.py` / `quant.py` / `opt.py` 原样存放于 `code/third_party/gptq_official/`，附 Apache-2.0 许可证，仅用于对照实验，不影响正式结果）
- 模型：[facebook/opt-125m](https://huggingface.co/facebook/opt-125m) 等
- 语料：WikiText-2

## 许可

代码以 MIT 许可发布；报告文本以 CC BY 4.0 发布；`code/third_party/` 中的代码版权归原作者，遵循其原始许可。
