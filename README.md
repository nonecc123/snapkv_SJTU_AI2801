# KV Cache 压缩算法复现与评测

## 项目简介

本项目复现了 3 种高效的 KV Cache 压缩算法，用于优化大型语言模型（LLM）的推理效率。这些算法在**不改变模型参数**的情况下，通过压缩 KV Cache 来减少显存占用和加速推理。

### 复现的算法

1. **Knorm (Key Norm)**
   - 论文：[Knorm (https://arxiv.org/pdf/2406.11430)](https://arxiv.org/pdf/2406.11430)
   - 原理：基于 key 向量的 L2 范数估计重要性。本仓库按 NVIDIA kvpress 参考实现复现，令 `score = -||K||_2`，再保留分数最高的 KV 对，即优先保留范数较小的 key。
   - 特点：完全不依赖注意力权重，仅从 key 向量的几何特征判断重要性，计算开销极低。注意该实现以参考代码行为为准，不采用“范数越大越重要”的直觉解释。

2. **SnapKV**
   - 论文：[SnapKV (https://arxiv.org/abs/2404.14469)](https://arxiv.org/abs/2404.14469)
   - 原理：使用最近 `window_size` 个 token 的注意力模式来估计之前 token 的重要性。通过对注意力权重进行平均池化平滑，然后保留得分最高的 token。
   - 特点：利用了注意力的局部性模式，在长文本上表现良好。

3. **PyramidKV**
   - 论文：[PyramidKV (https://arxiv.org/abs/2406.02069)](https://arxiv.org/abs/2406.02069)
   - 原理：基于观察——低层 Transformer 需要更多上下文，高层可以用更少的 token。动态调整各层的 KV Cache 大小，形成金字塔结构（低层多、高层少）。
   - 特点：层级自适应分配，比均匀压缩更合理。

三种算法的压缩思路不同：Knorm 基于 key 向量的几何特征（模长），SnapKV 基于注意力权重模式，PyramidKV 在 SnapKV 基础上引入层级自适应分配。

### 目标模型

- **EleutherAI/pythia-70m**：小型语言模型，6 层、8 头、hidden_size=512。

### 测试数据集

- **wikitext**：维基百科英文文本，完整下载 test split（共 4358 条）。评测时先过滤长度 ≤ 50 字符的条目，再按当前 PPL 和速度测试所需的最短 token 长度筛选，最后按 `--wikitext-max-samples` 取样。
- **pg-19**：超长文本数据集（Project Gutenberg 书籍），下载时仅获取 test split 的第 1 条。实际评测时再按对应任务的 token 长度截断。

### 项目结构

```
.
├── download.py              # 模型和数据集下载脚本
├── evaluate.py              # 评测脚本（PPL、速度指标）
├── requirements.txt         # Python 依赖
├── README.md                # 项目文档
├── presses/                 # KV Cache 压缩算法实现
│   ├── __init__.py
│   ├── base_press.py        # KV Cache 压缩基类
│   ├── knorm_press.py       # Knorm 算法（基于 Key 范数）
│   ├── snapkv_press.py      # SnapKV 算法（基于注意力模式）
│   └── pyramidkv_press.py   # PyramidKV 算法（层级自适应分配）
├── outputs/                 # 评测结果（运行evaluate.py后生成）
│   ├── wikitext/            # wikitext 数据集结果
│   │   ├── results.json
│   │   └── results.md
│   └── pg19/                # pg19 数据集结果
│       ├── results.json
│       └── results.md
├── model/                   # 模型文件（运行download.py后生成）
├── data/                    # 数据集文件（运行download.py后生成）
```

---

## 环境安装与数据准备

### 1. 创建 Conda 环境

```bash
# 创建新环境
conda create -n kvpress python=3.11 -y
conda activate kvpress

# 安装 PyTorch（CUDA 12.6）
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 下载模型和数据集

运行下载脚本，将模型和数据集下载到本地目录：

```bash
python download.py
```

下载脚本会：
- 将 `EleutherAI/pythia-70m` 模型下载到 `./model` 目录
- 将 `wikitext` 数据集下载到 `./data/wikitext` 目录
- 将 `pg-19` 数据集的第 1 条样本下载到 `./data/pg19` 目录

如果需要跳过某些下载，可以使用参数：
```bash
python download.py --skip-model      # 跳过模型下载
python download.py --skip-pg19       # 跳过 pg-19 下载
python download.py --skip-wikitext   # 跳过 wikitext 下载
```


## 代码运行指南

### 运行评测

评测脚本 `evaluate.py` 会自动在 wikitext 和 pg-19 两个数据集上，对 Baseline（无压缩）和 3 种压缩算法（Knorm、SnapKV、PyramidKV）进行全面对比评测，并输出带最优/最差标记的 Markdown 表格。

```bash
# 完整评测（所有算法 × 3 种压缩比 × 两个数据集）
python evaluate.py

# 仅评测特定算法
python evaluate.py --methods Knorm
python evaluate.py --methods Baseline Knorm SnapKV

# 仅评测特定数据集
python evaluate.py --datasets wikitext
python evaluate.py --datasets pg19
python evaluate.py --datasets wikitext pg19  # 等同于默认行为

# 组合：只在 pg19 上评测 Knorm
python evaluate.py --datasets pg19 --methods Knorm

# wikitext 限制样本数（pg19 不受影响，固定 1 条）
python evaluate.py --datasets wikitext --wikitext-max-samples 50

# 完整实验复现（每个方法串行重复 3 次，最终取平均）
python evaluate.py \
    --wikitext-max-samples 100 \
    --wikitext-context-length 256 \
    --wikitext-eval-length 32 \
    --pg19-context-length 1024 \
    --pg19-eval-length 128 \
    --wikitext-input-len 256 \
    --wikitext-max-new-tokens 32 \
    --pg19-input-len 1024 \
    --pg19-max-new-tokens 128 \
    --repeat-runs 3 \
    --seed 42 \
    --compression-ratios 0.25 0.5 0.75

# 自定义参数评测
python evaluate.py \
    --wikitext-context-length 256 \
    --wikitext-eval-length 32 \
    --pg19-context-length 1024 \
    --pg19-eval-length 128 \
    --wikitext-input-len 256 \
    --wikitext-max-new-tokens 32 \
    --pg19-input-len 1024 \
    --pg19-max-new-tokens 128 \
    --repeat-runs 3

# 仅测试单一压缩比（快速验证）
python evaluate.py --compression-ratios 0.5

# 组合使用：只测 Knorm 的 50% 压缩比
python evaluate.py --methods Knorm --compression-ratios 0.5

# 快速验证（wikitext 30 条样本）
python evaluate.py --wikitext-max-samples 30 --wikitext-context-length 256 --wikitext-eval-length 32

# 指定模型和数据集路径
python evaluate.py --model-dir /path/to/model --data-dir /path/to/data
```

评测完成后，结果会按数据集分别保存到 `outputs/` 目录：
- `outputs/{dataset}/results.json`：结构化 JSON 数据（可用于二次分析）
- `outputs/{dataset}/results.md`：Markdown 格式表格（可直接嵌入文档）

例如评测 wikitext 和 pg19 后：
- `outputs/wikitext/results.json` 和 `outputs/wikitext/results.md`
- `outputs/pg19/results.json` 和 `outputs/pg19/results.md`

### 命令行参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model-dir` | `./model` | 模型文件目录。若目录不存在，自动从 HuggingFace 在线加载 |
| `--data-dir` | `./data` | 数据集目录（需先运行 `download.py` 下载） |
| `--wikitext-context-length` | `256` | wikitext 的 PPL 测试 prompt 长度 |
| `--wikitext-eval-length` | `32` | wikitext 的 PPL 测试 target 长度 |
| `--pg19-context-length` | `1024` | pg19 的 PPL 测试 prompt 长度 |
| `--pg19-eval-length` | `128` | pg19 的 PPL 测试 target 长度 |
| `--wikitext-input-len` | `256` | wikitext 的速度测试输入长度 |
| `--wikitext-max-new-tokens` | `32` | wikitext 的速度测试生成长度 |
| `--pg19-input-len` | `1024` | pg19 的速度测试输入长度 |
| `--pg19-max-new-tokens` | `128` | pg19 的速度测试生成长度 |
| `--repeat-runs` | `1` | 每个方法重复运行的次数；最终表格对所有重复结果取平均 |
| `--compression-ratios` | `0.25 0.5 0.75` | 压缩比例列表。0.25 表示丢弃 25% 的 KV Cache，保留 75% |
| `--datasets` | 全部 | 要评测的数据集，可选 `wikitext`、`pg19`，可组合使用 |
| `--methods` | 全部 | 要评测的方法，可选 `Baseline`、`Knorm`、`SnapKV`、`PyramidKV`，可组合使用 |
| `--wikitext-max-samples` | `None` | wikitext 数据集的最大评测样本数（仅对 wikitext 有效，pg19 固定为 1 条）。默认使用全部满足当前长度要求的样本，设为 50 可快速验证 |
| `--output-dir` | `outputs` | 结果输出目录，按数据集自动创建子目录 |
| `--seed` | `42` | 随机种子；在相同模型、数据和软件环境下用于保持 PPL 可复现 |

### 评测指标

评测脚本记录以下 6 项指标，覆盖文本质量、推理速度和计算开销三个维度：

**文本质量指标：**

- **PPL (Perplexity，困惑度)**：衡量模型在压缩后的 KV Cache 上生成文本的质量。计算方式为 `exp(平均负对数似然)`。PPL 测试可分别指定 prompt 长度和 target 长度，PPL 越低表示模型预测越准确，文本质量越高。Baseline 的 PPL 是无压缩时的上限参考；压缩算法的 PPL 相对 Baseline 的增幅反映了压缩对文本质量的损失程度。例如 PPL 从 148 上升到 173（+16.7%），表示压缩导致模型困惑度增加了 16.7%。

**推理速度指标：**

- **TTFT (Time To First Token，首字延迟)**：从输入到生成第一个 token 所需的时间（毫秒）。包含 prefill 阶段的全部计算时间。对于压缩方法，还包括计算重要性分数和压缩 KV Cache 的开销。TTFT 越低，用户感知到的响应越快。

- **TPOT (Time Per Output Token，单 token 延迟)**：生成阶段除首 token 外的每个后续输出 token 平均耗时（毫秒）。计算方式为 `decode 总时间 / (生成 token 数 - 1)`。首 token 的时间计入 TTFT，后续 token 的时间计入 TPOT。速度评测固定生成对应数据集参数指定的 token 数（`--wikitext-max-new-tokens` 或 `--pg19-max-new-tokens`），不因 EOS 提前结束，以保证不同方法在同一输出长度下比较。

- **Throughput (吞吐量)**：单位时间内生成的 token 数（tokens/秒）。计算方式为 `生成 token 数 / (TTFT + decode 总时间)`。Throughput 综合反映了 prefill 和 decode 两个阶段的整体效率。

**计算开销指标：**

- **FLOPs (浮点运算次数)**：推理过程中的总浮点运算量（单位：G，即 10^9）。通过解析公式估算（非实测），包含 prefill 和 decode 两阶段。prefill 阶段的 FLOPs 与序列长度的平方成正比；decode 阶段的 FLOPs 与压缩后的 KV Cache 长度成正比。KV Cache 压缩主要节省 decode 阶段的 FLOPs。

- **压缩后长度**：KV Cache 压缩后每层保留 token 数的平均值。Knorm 和 SnapKV 各层预算相同；PyramidKV 各层预算不同，因此表格展示跨层平均长度，FLOPs 估算也按每层实际长度计算。

---

## 实验结果与性能报告

### 评测设置

**评测参数**：`--wikitext-max-samples 100 --wikitext-context-length 256 --wikitext-eval-length 32 --pg19-context-length 1024 --pg19-eval-length 128 --wikitext-input-len 256 --wikitext-max-new-tokens 32 --pg19-input-len 1024 --pg19-max-new-tokens 128 --repeat-runs 3 --seed 42`

**硬件环境**：
- **GPU**：NVIDIA GeForce RTX 4060 Laptop GPU（8GB 显存）
- **CPU**：13th Gen Intel Core i9-13900H
- **内存**：16GB
- **操作系统**：Windows 11


**数据集选取与截断机制**：
- **wikitext**：从已下载的 test split（共 4358 条）中过滤长度 ≤ 50 字符的条目，再保留 token 数不少于 `max(256 + 32, 256) = 288` 的文本，最后通过 `np.linspace` 从中均匀抽取 100 条样本。
- **pg-19**：使用下载时获取的第 1 条书。PPL 测试时直接取前 `1024 + 128 = 1152` 个 token，速度测试时直接取前 `1024` 个 token；`--pg19-max-new-tokens 128` 只控制生成长度，不参与输入截断。

**预热机制**：

评测脚本在正式测量前执行两层预热，目的是减少冷启动带来的偏差：

1. **全局 GPU 预热**：模型加载完成后，使用随机输入执行 5 次 forward pass，预热 CUDA kernel 编译和 GPU 缓存。
2. **逐样本预热**：每个样本正式测量前，先用前 64 个 token 做一次不计时的 forward pass。

注：预热仅能减轻冷启动偏差，**无法消除** GPU 热降频、系统后台负载等因素带来的波动。

**可复现性说明**：

- **PPL（困惑度）**：在相同模型、数据、软件版本和随机种子下应保持一致。本实验的 3 次重复运行中，所有方法的 PPL 都完全相同。
- **速度指标（TTFT、TPOT、Throughput）**：**不能保证复现**。即使在同一台机器上，速度也会受多种非算法因素影响：
  - GPU 动态加速频率、温度、散热和功耗策略，笔记本 GPU 尤其明显
  - CPU 调度、操作系统后台任务、杀毒软件、磁盘与内存活动
  - CUDA kernel 缓存、驱动状态、显存分配状态和先前工作负载
  - 是否接电、系统电源模式、风扇策略以及实验执行顺序
- 因此本报告对每个配置串行重复运行 3 次，最终表格中的 `TTFT`、`TPOT` 和 `Throughput` 均为 3 次平均值；PPL、FLOPs 和压缩后长度则先检查 3 次完全一致，再写入最终表格。
- 本实验在 NVIDIA GeForce RTX 4060 Laptop GPU（8GB）上完成，速度指标只代表该硬件和当时机器状态下的平均表现。

**PPL 计算方式**：

PPL（困惑度）的数学定义为：

$$
\mathrm{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log P(x_i \mid x_1,\ldots,x_{i-1})\right)
$$

其中 $N$ 为评估的 token 数，$P(x_i \mid x_1,\ldots,x_{i-1})$ 为模型在给定前文条件下预测当前 token 的概率。

具体实现中，PPL 测试直接使用指定长度切分文本。本次实验中，wikitext 使用前 `256` 个 token 作为 context、后续 `32` 个 token 作为 target；pg19 使用前 `1024` 个 token 作为 context、后续 `128` 个 token 作为 target。每种压缩方法评估的 target 范围完全一致：

- **Baseline**：不注册压缩 hook，但使用与压缩方法一致的两阶段流程。先输入 context 建立完整 KV Cache，并用 context 最后一个位置的 logits 计算 target 第一个 token 的负对数似然；随后逐 token decode target，累加后续 target token 的负对数似然。这样可以避免 fp16 下“一次完整 forward”和“cache decode”两条路径的数值差异影响对比。

- **压缩方法**：分两步——(1) Prefill：输入 context 部分，forward hook 在每层 attention 完成后压缩 KV Cache，并使用 context 最后一个位置的 logits 计算 target 第一个 token 的负对数似然；(2) Decode：从 target 的第一个 token 开始逐 token 送入模型，每步用输出 logits 预测下一个 target token，累加负对数似然。最终 PPL = `exp(平均负对数似然)`。

### 评测结果

> **图例**：🟢 **加粗** = 所有方法中该指标最优，🔴 *斜体* = 所有方法中该指标最差，比较时包含 Baseline。括号内为相对 Baseline 的变化百分比。

> 下列表格由 `python evaluate.py --wikitext-max-samples 100 --wikitext-context-length 256 --wikitext-eval-length 32 --pg19-context-length 1024 --pg19-eval-length 128 --wikitext-input-len 256 --wikitext-max-new-tokens 32 --pg19-input-len 1024 --pg19-max-new-tokens 128 --repeat-runs 3 --seed 42` 生成。`TTFT`、`TPOT` 和 `Throughput` 为 3 次平均值；PPL、FLOPs 和压缩后长度在 3 次实验中完全一致。

<p align="center"><strong>表 1：wikitext 数据集评测结果（100 条样本，速度指标为 3 次平均）</strong></p>

| 方法 | 压缩比 | PPL | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | FLOPs (G) | 压缩后长度 |
|------|--------|-----|-----------|-----------|-------------------|-----------|-----------|
| Baseline | N/A | 🟢 **72.1837** | 11.0642 | 6.7950 | 177.7008 | 🔴 *18.1255* | 256 |
| Knorm_0.25 | 0.25 | 81.6109 (+13.1%) | 10.0524 (-9.1%) | 5.1481 (-24.2%) | 220.7982 (+24.3%) | 18.1003 (-0.1%) | 192 |
| SnapKV_0.25 | 0.25 | 77.9068 (+7.9%) | 11.6787 (+5.6%) | 4.0509 (-40.4%) | 242.9940 (+36.7%) | 18.1003 (-0.1%) | 192 |
| PyramidKV_0.25 | 0.25 | 77.9068 (+7.9%) | 11.4102 (+3.1%) | 3.8695 (-43.1%) | 248.2474 (+39.7%) | 18.1003 (-0.1%) | 192 |
| Knorm_0.5 | 0.5 | 100.1168 (+38.7%) | 🟢 **8.7393 (-21.0%)** | 4.3419 (-36.1%) | 244.4101 (+37.5%) | 18.0752 (-0.3%) | 128 |
| SnapKV_0.5 | 0.5 | 85.7533 (+18.8%) | 11.4793 (+3.8%) | 🟢 **3.6689 (-46.0%)** | 🟢 **259.2184 (+45.9%)** | 18.0752 (-0.3%) | 128 |
| PyramidKV_0.5 | 0.5 | 86.3538 (+19.6%) | 12.6259 (+14.1%) | 4.2407 (-37.6%) | 240.4276 (+35.3%) | 18.0752 (-0.3%) | 128 |
| Knorm_0.75 | 0.75 | 🔴 *146.8435 (+103.4%)* | 13.9623 (+26.2%) | 8.8968 (+30.9%) | 120.6022 (-32.1%) | 🟢 **18.0500 (-0.4%)** | 64 |
| SnapKV_0.75 | 0.75 | 101.0586 (+40.0%) | 19.5391 (+76.6%) | 8.9920 (+32.3%) | 112.3810 (-36.8%) | 🟢 **18.0500 (-0.4%)** | 64 |
| PyramidKV_0.75 | 0.75 | 101.0586 (+40.0%) | 🔴 *20.1094 (+81.8%)* | 🔴 *9.0376 (+33.0%)* | 🔴 *108.3197 (-39.0%)* | 🟢 **18.0500 (-0.4%)** | 64 |

<p align="center"><strong>表 2：pg19 数据集评测结果（1 条样本，速度指标为 3 次平均）</strong></p>

| 方法 | 压缩比 | PPL | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | FLOPs (G) | 压缩后长度 |
|------|--------|-----|-----------|-----------|-------------------|-----------|-----------|
| Baseline | N/A | 🟢 **26.0201** | 🟢 **18.7468** | 8.9500 | 110.8324 | 🔴 *83.4491* | 1024 |
| Knorm_0.25 | 0.25 | 29.1908 (+12.2%) | 22.1541 (+18.2%) | 🔴 *9.2118 (+2.9%)* | 🔴 *107.6163 (-2.9%)* | 83.0464 (-0.5%) | 768 |
| SnapKV_0.25 | 0.25 | 28.7829 (+10.6%) | 29.5222 (+57.5%) | 8.1495 (-8.9%) | 121.3235 (+9.5%) | 83.0464 (-0.5%) | 768 |
| PyramidKV_0.25 | 0.25 | 28.7462 (+10.5%) | 29.5471 (+57.6%) | 9.1169 (+1.9%) | 107.8088 (-2.7%) | 83.0464 (-0.5%) | 768 |
| Knorm_0.5 | 0.5 | 32.5840 (+25.2%) | 21.3124 (+13.7%) | 8.1794 (-8.6%) | 121.3963 (+9.5%) | 82.6438 (-1.0%) | 512 |
| SnapKV_0.5 | 0.5 | 27.4977 (+5.7%) | 25.4709 (+35.9%) | 🟢 **7.8501 (-12.3%)** | 🟢 **134.7596 (+21.6%)** | 82.6438 (-1.0%) | 512 |
| PyramidKV_0.5 | 0.5 | 28.5141 (+9.6%) | 30.2488 (+61.4%) | 7.9142 (-11.6%) | 123.6977 (+11.6%) | 82.6438 (-1.0%) | 512 |
| Knorm_0.75 | 0.75 | 🔴 *36.1740 (+39.0%)* | 24.7379 (+32.0%) | 8.1543 (-8.9%) | 120.8844 (+9.1%) | 🟢 **82.2411 (-1.4%)** | 256 |
| SnapKV_0.75 | 0.75 | 27.1467 (+4.3%) | 30.6077 (+63.3%) | 8.3719 (-6.5%) | 117.1406 (+5.7%) | 🟢 **82.2411 (-1.4%)** | 256 |
| PyramidKV_0.75 | 0.75 | 27.1467 (+4.3%) | 🔴 *34.7896 (+85.6%)* | 8.6728 (-3.1%) | 112.7110 (+1.7%) | 🟢 **82.2411 (-1.4%)** | 256 |

### 结果分析

1. **wikitext 上，压缩会带来质量损失，但中等压缩已经能换来明显 decode 收益。**
   Baseline 的 PPL 最低，为 `72.1837`。Knorm 在压缩比提高后退化最明显，`0.75` 时 PPL 升到 `146.8435`；SnapKV 和 PyramidKV 在相同压缩比下保持得更好。速度方面，`Knorm_0.5` 的 `TTFT` 最低，为 `8.7393 ms`；`SnapKV_0.5` 的 `TPOT` 最低、`Throughput` 最高，分别为 `3.6689 ms` 和 `259.2184 tok/s`。

2. **在 wikitext 上，注意力型方法比 Knorm 更稳。**
   三个压缩比下，SnapKV 和 PyramidKV 的 PPL 都低于 Knorm；`0.25` 时二者都是 `77.9068`，`0.75` 时也都控制在 `101.0586`，明显好于 Knorm 的 `146.8435`。在固定 `256` token context 的设置下，基于注意力模式选择 token 的方法更能保留对后续预测有用的信息。

3. **在 pg19 长文本上，SnapKV 和 PyramidKV 更能保留文本质量。**  
   `0.25` 压缩时，PyramidKV 的压缩 PPL 最低，为 `28.7462`；`0.5` 压缩时，SnapKV 最低，为 `27.4977`；`0.75` 压缩时，SnapKV 和 PyramidKV 都是 `27.1467`，明显优于 Knorm 的 `36.1740`。这说明在长上下文下，依赖注意力分布选择 token 的方法仍然更有优势。

4. **没有一种方法在所有指标上都占优。**  
   Baseline 在两个数据集上都拥有最低 PPL；它在 pg19 上还保持了最低 `TTFT`。wikitext 上，`Knorm_0.5` 的 `TTFT` 最低，`SnapKV_0.5` 的 `TPOT` 和 `Throughput` 最好；pg19 上，`SnapKV_0.5` 也拿到最佳 `TPOT` 和 `Throughput`。这说明压缩策略是否带来收益，和压缩方法本身、输入长度、生成长度以及额外开销都有关系。

5. **FLOPs 的下降方向正确，但绝对幅度很小。**  
   两个数据集都呈现出“压缩比越高，FLOPs 越低”的趋势。wikitext 在 `0.75` 压缩下下降约 `0.4%`，pg19 下降约 `1.4%`。说明更长输入和更长生成会放大 cache 缩短带来的收益，但总计算量仍然主要由 prefill 和前馈部分占据。

6. **当前实验中的加速幅度受到小模型设置限制。**  
   本实验使用的 `pythia-70m` 只有 6 层、hidden size 为 512，模型规模较小，KV Cache 相关计算在总计算量中的占比有限；wikitext 速度测试只生成 `32` 个 token，pg19 速度测试生成 `128` 个 token，压缩主要节省的 decode 开销仍然有限。因此，虽然三种方法都按预期减少了 KV Cache 长度，但在当前配置下，FLOPs 和端到端速度的改善都较有限。若换用更大模型、更长上下文和更长生成长度，KV Cache 压缩带来的收益通常会更明显。
