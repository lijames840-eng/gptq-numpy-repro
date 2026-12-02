GPTQ 复现 · 运行说明 (code/ReadMe)
================================================================
本文件说明 code/ 目录下各脚本的运行方式；仓库层面的介绍见根目录 README.md。


一、运行环境（实测）
----------------------------------------------------------------
操作系统    Windows 11
Python      3.9.25
NumPy       1.24.4
SciPy       1.11.4
Matplotlib  3.7.5
PyTorch     2.0.1+cu118（仅真实模型前向使用）
GPU         NVIDIA GeForce RTX 3060 Laptop，6 GB 显存
显存实测    OPT-125M fp16 batch=1 峰值 0.98 GB；OPT-1.3B fp16 峰值 4.45 GB

安装：
    pip install -r requirements-core.txt -i https://pypi.tuna.tsinghua.edu.cn/simple   # 只跑测试
    # 真实模型另需：pip install -r requirements.txt

模型与语料下载（huggingface.co 不可直连时使用镜像）：
    set HF_ENDPOINT=https://hf-mirror.com


二、目录结构
----------------------------------------------------------------
code/
  README.md              本文件
  requirements.txt       依赖清单
  src/
    quantizer.py         对称/非对称、per-row/per-group 均匀量化
    hessian.py           Gram 矩阵 H=2XXᵀ、阻尼、Cholesky、条件数
    gptq_core.py         逐列 GPTQ + 误差补偿（chol / downdate / rtn 三种）
    baselines.py         RTN 与无补偿逐列基线
    synthetic_data.py    可控相关结构的 W / X 生成
    model_utils.py       模型加载、激活采集、困惑度评测
    metrics.py           输出误差、权重误差、压缩率、网格合法性
    plots.py             统一出图样式（PDF / SVG 矢量）
  tests/run_tests.py     T1–T9 正确性测试（无需 pytest）
  scripts/
    preflight.py         环境 / 网络 / 测试 / 规模基准 / 出图 五项前置检查
    bench_model_layers.py 按 OPT 真实层形状外推量化耗时
    prep_data.py         下载 WikiText-2 并转纯文本
    smoke_opt.py         OPT-125M 端到端冒烟（下载→加载→抓激活→单层量化）
    ppl_smoke.py         困惑度通道与显存/吞吐测试
    compare_*.py / diagnose_*.py / locate_divergence.py
                         与官方实现逐层对照、定位分叉点等诊断脚本
  reports/               前置检查报告
  results/               实验输出（*.csv、SUMMARY.md）
  figures/               实验图（PDF + SVG）


三、路径约定
----------------------------------------------------------------
模型目录通过环境变量指定，默认值仅为占位：

    OPT_125M_PATH   默认 hf_models/opt-125m
    HF_MODELS_DIR   默认 hf_models（scripts/smoke_opt.py 的缓存目录）

Windows 下：
    set OPT_125M_PATH=D:\your\models\opt-125m
Linux / macOS 下：
    export OPT_125M_PATH=/path/to/opt-125m

也可直接在命令行用 --model 覆盖。


四、运行顺序与命令
----------------------------------------------------------------
（1）正确性测试（约 5 秒，无需模型）
    python tests/run_tests.py
    预期：通过 9 / 9

（2）前置检查（约 45 秒，生成 reports/preflight.json 与 preflight.md）
    python scripts/preflight.py

（3）按真实层形状估算整模型量化耗时（约 1 分钟）
    python scripts/bench_model_layers.py

（4）准备语料（首次约 30 秒，需联网）
    set HF_ENDPOINT=https://hf-mirror.com
    python scripts/prep_data.py
    产物：data/wikitext2_train.txt（约 11 MB）、data/wikitext2_test.txt（约 1.3 MB）

（5）真实模型通道自检
    python scripts/smoke_opt.py
    python scripts/ppl_smoke.py <opt-125m 路径> fp16 1


五、随机性与可复现
----------------------------------------------------------------
所有随机数由 numpy.random.default_rng(seed) 生成，seed 在脚本内显式给定；
合成实验默认从 seed = 0 起；真实模型实验不涉及随机采样（校准集按顺序切分）。
绘图统一由 src/plots.py 输出 PDF / SVG 矢量文件。


六、实验脚本（E1–E5）
----------------------------------------------------------------
python run_synthetic.py           # E1 合成对照、E2 比特、E3 校准/阻尼、E4 分组（约 90 秒）
python run_layers.py              # E1b/E2/E3/E4 在 OPT-125M 真实层上（约 2 分钟）
python run_opt.py --model %OPT_125M_PATH% --tag opt-125m-32k --tokens 32768 \
       --configs "fp16,rtn4,gptq4,rtn3,gptq3" --groups 128          # E5，约 8 分钟
python run_opt.py --model %OPT_125M_PATH% --tag opt-1.3b --tokens 8192 \
       --configs "fp16,rtn4,gptq4,rtn3,gptq3" --groups 128          # E5，约 65 分钟
python make_figures.py            # 从 results/*.csv 重绘全部图（PDF + SVG）
python summarize.py               # 生成 results/SUMMARY.md

输出：results/*.csv、results/SUMMARY.md、figures/*.pdf、figures/*.svg


七、实验结果速览（实测）
----------------------------------------------------------------
OPT-125M（校准 32k token）：
  FP16 27.377 | RTN-4 30.067 | GPTQ-4 29.447 | RTN-3 51.658 | GPTQ-3 40.193
OPT-1.3B（校准 8k token）：
  FP16 14.652 | RTN-4 15.386 | GPTQ-4 15.292 | RTN-3 123.089 | GPTQ-3 18.452

真实层（OPT-125M，留出激活评测）：同比特下 GPTQ 相对 RTN 降低误差 9%–37%，
4-bit 与 3-bit 一致；48 组（6 层 × 4 个比特，g=128 与不分组各 24 组）中无一反例。

已知偏差：
1. 校准量小于论文（论文 128×2048 = 262k token；本项目 8k/32k），因此 4-bit 的绝对
   困惑度高于论文，增益幅度也偏小；
2. 本项目用 NumPy/PyTorch 实现，未使用官方 CUDA 内核，故不报告端到端加速比；
3. 合成高斯数据（E1）是负对照：其上 GPTQ 不优于 RTN，说明收益依赖真实激活的
   各向异性，不能把"GPTQ 必然更好"当作结论。


八、补跑实验（对齐论文 Table 3 口径：per-row、不分组）
----------------------------------------------------------------
python run_opt.py --model %OPT_125M_PATH% --tag opt-125m-ginf --tokens 32768 \
       --configs "fp16,rtn4,gptq4,rtn3,gptq3" --groups -1          # 约 5 分钟
python run_opt.py --model <opt-350m 路径> --tag opt-350m-ginf --tokens 32768 \
       --configs "fp16,rtn4,gptq4,rtn3,gptq3" --groups -1          # 约 12 分钟
python run_opt.py --model <opt-1.3b 路径> --tag opt-1.3b-ginf --tokens 8192 \
       --configs "rtn4,gptq4,rtn3,gptq3" --groups -1               # 约 55 分钟


九、开源代码来源
----------------------------------------------------------------
third_party/gptq_official/ 取自 https://github.com/IST-DASLab/gptq
（main 分支的 gptq.py、quant.py、opt.py），仅用于对照实验，版权归原作者。
