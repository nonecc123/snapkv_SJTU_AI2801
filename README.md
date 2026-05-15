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

- **wikitext**：维基百科英文文本，完整下载 test split（共 4358 条）。评测时过滤长度 ≤ 50 字符的条目，取全部约 1940 条有效文本中的`wikitext-max-samples`条，每条通过 tokenizer 截断到 `max_context_length` 个 token。
- **pg-19**：超长文本数据集（Project Gutenberg 书籍），下载时仅获取 test split 的第 1 条。评测时截断到 `max_context_length * 4` 个字符。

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

评测脚本 `evaluate.py` 会自动在 wikitext 和 pg-19 两个数据集上，对 Baseline（无压缩）和 3 种压缩算法（Knorm、SnapKV、PyramidKV）进行全面对比评测，并输出带颜色标注的 Markdown 表格。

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

# 自定义参数评测
python evaluate.py \
    --max-context-length 512 \
    --max-new-tokens 64 \
    --compression-ratios 0.25 0.5 0.75

# 仅测试单一压缩比（快速验证）
python evaluate.py --compression-ratios 0.5

# 组合使用：只测 Knorm 的 50% 压缩比
python evaluate.py --methods Knorm --compression-ratios 0.5

# 快速验证（wikitext 30 条样本）
python evaluate.py --wikitext-max-samples 30 --max-context-length 512 --max-new-tokens 64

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
| `--max-new-tokens` | `128` | 速度评测时固定生成的 token 数。PPL 评测不受此参数影响 |
| `--max-context-length` | `1024` | tokenizer 截断长度。每条文本会被截断到此长度的 token 数 |
| `--compression-ratios` | `0.25 0.5 0.75` | 压缩比例列表。0.25 表示丢弃 25% 的 KV Cache，保留 75% |
| `--datasets` | 全部 | 要评测的数据集，可选 `wikitext`、`pg19`，可组合使用 |
| `--methods` | 全部 | 要评测的方法，可选 `Baseline`、`Knorm`、`SnapKV`、`PyramidKV`，可组合使用 |
| `--wikitext-max-samples` | `None` | wikitext 数据集的最大评测样本数（仅对 wikitext 有效，pg19 固定为 1 条）。默认使用全部有效样本（约 1940 条），设为 50 可快速验证 |
| `--output-dir` | `outputs` | 结果输出目录，按数据集自动创建子目录 |
| `--seed` | `42` | 随机种子；在相同模型、数据和软件环境下用于保持 PPL 可复现 |

### 评测指标

评测脚本记录以下 6 项指标，覆盖文本质量、推理速度和计算开销三个维度：

**文本质量指标：**

- **PPL (Perplexity，困惑度)**：衡量模型在压缩后的 KV Cache 上生成文本的质量。计算方式为 `exp(平均负对数似然)`。PPL 越低表示模型预测越准确，文本质量越高。Baseline 的 PPL 是无压缩时的上限参考；压缩算法的 PPL 相对 Baseline 的增幅反映了压缩对文本质量的损失程度。例如 PPL 从 148 上升到 173（+16.7%），表示压缩导致模型困惑度增加了 16.7%。

**推理速度指标：**

- **TTFT (Time To First Token，首字延迟)**：从输入到生成第一个 token 所需的时间（毫秒）。包含 prefill 阶段的全部计算时间。对于压缩方法，还包括计算重要性分数和压缩 KV Cache 的开销。TTFT 越低，用户感知到的响应越快。

- **TPOT (Time Per Output Token，单 token 延迟)**：生成阶段除首 token 外的每个后续输出 token 平均耗时（毫秒）。计算方式为 `decode 总时间 / (生成 token 数 - 1)`。首 token 的时间计入 TTFT，后续 token 的时间计入 TPOT。速度评测固定生成 `max_new_tokens` 个 token，不因 EOS 提前结束，以保证不同方法在同一输出长度下比较。

- **Throughput (吞吐量)**：单位时间内生成的 token 数（tokens/秒）。计算方式为 `生成 token 数 / (TTFT + decode 总时间)`。Throughput 综合反映了 prefill 和 decode 两个阶段的整体效率。

**计算开销指标：**

- **FLOPs (浮点运算次数)**：推理过程中的总浮点运算量（单位：G，即 10^9）。通过解析公式估算（非实测），包含 prefill 和 decode 两阶段。prefill 阶段的 FLOPs 与序列长度的平方成正比；decode 阶段的 FLOPs 与压缩后的 KV Cache 长度成正比。KV Cache 压缩主要节省 decode 阶段的 FLOPs。

- **压缩后长度**：KV Cache 压缩后每层保留 token 数的平均值。Knorm 和 SnapKV 各层预算相同；PyramidKV 各层预算不同，因此表格展示跨层平均长度，FLOPs 估算也按每层实际长度计算。

---

## 实验结果与性能报告

### 评测设置

**评测参数**：`--wikitext-max-samples 100 --max-context-length 512 --max-new-tokens 64 --seed 42`

**硬件环境**：
- **GPU**：NVIDIA GeForce RTX 4060 Laptop GPU（8GB 显存）
- **CPU**：13th Gen Intel Core i9-13900H
- **内存**：16GB
- **操作系统**：Windows 11


**数据集选取与截断机制**：
- **wikitext**：从已下载的 test split（共 4358 条）中过滤长度 ≤ 50 字符的条目，得到约 1940 条有效文本。通过 `np.linspace` 从中均匀抽取 100 条作为评测样本，每条通过 tokenizer 截断到 512 个 token。
- **pg-19**：使用下载时获取的第 1 条书，评测前截断到 `max_context_length × 4 = 2048` 个字符。

**预热机制**：

评测脚本在正式测量前执行两层预热，目的是减少冷启动带来的偏差：

1. **全局 GPU 预热**：模型加载完成后，使用随机输入执行 5 次 forward pass，预热 CUDA kernel 编译和 GPU 缓存。
2. **逐样本预热**：每个样本正式测量前，先用前 64 个 token 做一次不计时的 forward pass。

注：预热仅能减轻冷启动偏差，**无法消除** GPU 热降频、系统后台负载等因素带来的波动。

**可复现性说明**：

- **PPL（困惑度）**：在相同模型、数据、软件版本和随机种子下应保持一致。本实验的 5 次重复运行中，所有方法的 PPL 都完全相同。
- **速度指标（TTFT、TPOT、Throughput）**：**不能保证复现**。即使在同一台机器上，速度也会受多种非算法因素影响：
  - GPU 动态加速频率、温度、散热和功耗策略，笔记本 GPU 尤其明显
  - CPU 调度、操作系统后台任务、杀毒软件、磁盘与内存活动
  - CUDA kernel 缓存、驱动状态、显存分配状态和先前工作负载
  - 是否接电、系统电源模式、风扇策略以及实验执行顺序
- 因此本报告对每个配置重复运行 5 次，最终表格中的 `TTFT`、`TPOT` 和 `Throughput` 均为 5 次平均值；PPL、FLOPs 和压缩后长度则先检查 5 次完全一致，再写入最终表格。
- 本实验在 NVIDIA GeForce RTX 4060 Laptop GPU（8GB）上完成，速度指标只代表该硬件和当时机器状态下的平均表现。

**PPL 计算方式**：

PPL（困惑度）的数学定义为：

$$PPL = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log P(x_i \mid x_{<i})\right)$$

其中 $N$ 为评估的 token 数，$P(x_i \mid x_{<i})$ 为模型在给定前文条件下预测当前 token 的概率。

具体实现中，将每条文本按 50/50 比例划分为 context（前半部分）和 target（后半部分），每种压缩方法评估的 target 范围完全一致：

- **Baseline**：不注册压缩 hook，但使用与压缩方法一致的两阶段流程。先输入 context 建立完整 KV Cache，并用 context 最后一个位置的 logits 计算 target 第一个 token 的负对数似然；随后逐 token decode target，累加后续 target token 的负对数似然。这样可以避免 fp16 下“一次完整 forward”和“cache decode”两条路径的数值差异影响对比。

- **压缩方法**：分两步——(1) Prefill：输入 context 部分，forward hook 在每层 attention 完成后压缩 KV Cache，并使用 context 最后一个位置的 logits 计算 target 第一个 token 的负对数似然；(2) Decode：从 target 的第一个 token 开始逐 token 送入模型，每步用输出 logits 预测下一个 target token，累加负对数似然。最终 PPL = `exp(平均负对数似然)`。

### 评测结果

> **图例**：<font color="green">**绿色加粗**</font> = 所有方法中该指标最优，<font color="red">*红色斜体*</font> = 所有方法中该指标最差，比较时包含 Baseline。括号内为相对 Baseline 的变化百分比。

> 下列表格由 `python evaluate.py --wikitext-max-samples 100 --max-context-length 512 --max-new-tokens 64 --seed 42` 运行 5 次后，汇总生成。`TTFT`、`TPOT` 和 `Throughput` 为 5 次平均值；PPL、FLOPs 和压缩后长度在 5 次实验中完全一致。

<p align="center"><strong>表 1：wikitext 数据集评测结果（100 条样本，速度指标为 5 次平均）</strong></p>

| 方法 | 压缩比 | PPL | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | FLOPs (G) | 压缩后长度 |
|------|--------|-----|-----------|-----------|-------------------|-----------|-----------|
| Baseline | N/A | <font color="green">**89.8056**</font> | <font color="green">**6.4554**</font> | 4.3916 | 232.3391 | <font color="red">*12.6071*</font> | 139 |
| Knorm_0.25 | 0.25 | 101.6803 (+13.2%) | 7.1336 (+10.5%) | 4.2287 (-3.7%) | 236.9817 (+2.0%) | 12.5794 (-0.2%) | 104 |
| SnapKV_0.25 | 0.25 | 108.3112 (+20.6%) | 10.4836 (+62.4%) | 4.1819 (-4.8%) | 236.1743 (+1.7%) | 12.5794 (-0.2%) | 104 |
| PyramidKV_0.25 | 0.25 | 107.2303 (+19.4%) | 10.3499 (+60.3%) | 4.1798 (-4.8%) | 236.1596 (+1.6%) | 12.5796 (-0.2%) | 105 |
| Knorm_0.5 | 0.5 | 129.5990 (+44.3%) | 7.3615 (+14.0%) | 4.2625 (-2.9%) | 236.5928 (+1.8%) | 12.5520 (-0.4%) | 69 |
| SnapKV_0.5 | 0.5 | 151.0283 (+68.2%) | 10.4293 (+61.6%) | 4.1629 (-5.2%) | 237.2553 (+2.1%) | 12.5520 (-0.4%) | 69 |
| PyramidKV_0.5 | 0.5 | 149.6214 (+66.6%) | 10.2492 (+58.8%) | <font color="green">**4.1450 (-5.6%)**</font> | 237.6090 (+2.3%) | 12.5522 (-0.4%) | 70 |
| Knorm_0.75 | 0.75 | 154.0727 (+71.6%) | 7.2223 (+11.9%) | 4.1623 (-5.2%) | <font color="green">**239.4693 (+3.1%)**</font> | <font color="green">**12.5245 (-0.7%)**</font> | 34 |
| SnapKV_0.75 | 0.75 | <font color="red">*186.7704 (+108.0%)*</font> | 10.5044 (+62.7%) | 4.2048 (-4.3%) | 238.1666 (+2.5%) | <font color="green">**12.5245 (-0.7%)**</font> | 34 |
| PyramidKV_0.75 | 0.75 | 186.7068 (+107.9%) | <font color="red">*11.0597 (+71.3%)*</font> | <font color="red">*4.3937 (+0.0%)*</font> | <font color="red">*230.1501 (-0.9%)*</font> | 12.5249 (-0.7%) | 35 |

<p align="center"><strong>表 2：pg19 数据集评测结果（1 条样本，速度指标为 5 次平均）</strong></p>

| 方法 | 压缩比 | PPL | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | FLOPs (G) | 压缩后长度 |
|------|--------|-----|-----------|-----------|-------------------|-----------|-----------|
| Baseline | N/A | <font color="green">**34.9610**</font> | <font color="green">**8.9067**</font> | 4.1507 | 239.8888 | <font color="red">*38.0755*</font> | 512 |
| Knorm_0.25 | 0.25 | 40.2626 (+15.2%) | 9.7278 (+9.2%) | 4.0904 (-1.5%) | 242.1560 (+0.9%) | 37.9748 (-0.3%) | 384 |
| SnapKV_0.25 | 0.25 | 37.9948 (+8.7%) | 13.0968 (+47.0%) | <font color="red">*4.2097 (+1.4%)*</font> | <font color="red">*232.4570 (-3.1%)*</font> | 37.9748 (-0.3%) | 384 |
| PyramidKV_0.25 | 0.25 | 37.9948 (+8.7%) | <font color="red">*15.1501 (+70.1%)*</font> | 4.0550 (-2.3%) | 238.0355 (-0.8%) | 37.9748 (-0.3%) | 384 |
| Knorm_0.5 | 0.5 | 43.6806 (+24.9%) | 9.1549 (+2.8%) | 4.0514 (-2.4%) | 244.2957 (+1.8%) | 37.8742 (-0.5%) | 256 |
| SnapKV_0.5 | 0.5 | 39.0864 (+11.8%) | 11.6788 (+31.1%) | <font color="green">**3.8103 (-8.2%)**</font> | <font color="green">**254.3479 (+6.0%)**</font> | 37.8742 (-0.5%) | 256 |
| PyramidKV_0.5 | 0.5 | 40.2912 (+15.2%) | 12.6971 (+42.6%) | 3.9794 (-4.1%) | 243.8565 (+1.7%) | 37.8742 (-0.5%) | 256 |
| Knorm_0.75 | 0.75 | <font color="red">*46.0675 (+31.8%)*</font> | 9.2072 (+3.4%) | 4.0888 (-1.5%) | 243.9042 (+1.7%) | <font color="green">**37.7735 (-0.8%)**</font> | 128 |
| SnapKV_0.75 | 0.75 | 42.2382 (+20.8%) | 11.7828 (+32.3%) | 4.0188 (-3.2%) | 243.0827 (+1.3%) | <font color="green">**37.7735 (-0.8%)**</font> | 128 |
| PyramidKV_0.75 | 0.75 | 42.2382 (+20.8%) | 12.8376 (+44.1%) | 3.9454 (-4.9%) | 245.4756 (+2.3%) | <font color="green">**37.7735 (-0.8%)**</font> | 128 |

### 结果分析

1. **wikitext 上，压缩带来的主要代价是 PPL 上升，而速度收益很有限。**  
   Baseline 的 PPL 最低，为 `89.8056`。随着压缩比从 `0.25` 提高到 `0.75`，三种方法的 PPL 都明显上升，说明丢弃更多 KV 后文本建模质量持续下降。与此同时，`Throughput` 的最高提升只有 `+3.1%`，说明在当前短上下文、短生成长度和小模型设置下，压缩并没有换来很明显的端到端加速。

2. **在 wikitext 这种较短上下文场景中，Knorm 的质量保持最好。**  
   三个压缩比下，Knorm 都是压缩方法里 PPL 最低的：`101.6803`、`129.5990`、`154.0727`。SnapKV 和 PyramidKV 的 PPL 更高，尤其在 `0.75` 压缩时都超过 `186`。这说明本实验的 wikitext 样本平均长度只有约 `139` 个 token，基于注意力模式和分层预算的复杂策略还没有充分发挥长上下文优势，简单的 Knorm 反而更稳。

3. **在 pg19 长文本上，SnapKV 和 PyramidKV 更能保留文本质量。**  
   `0.25` 压缩时，SnapKV 和 PyramidKV 的 PPL 都是 `37.9948`，明显优于 Knorm 的 `40.2626`；`0.5` 压缩时，SnapKV 仍保持最优压缩 PPL `39.0864`；`0.75` 压缩时，SnapKV 和 PyramidKV 都是 `42.2382`，也优于 Knorm 的 `46.0675`。这说明依赖注意力分布选择 token 的方法在长上下文中更有价值，因为它们更容易保留真正影响后续预测的历史信息。

4. **没有一种方法在所有指标上都占优。**  
   Baseline 在两个数据集上都拥有最低 PPL 和最低 TTFT，因为它没有压缩开销。Knorm 的 TTFT 最接近 Baseline，说明它适合强调低额外开销的场景；SnapKV 在 pg19 的 `0.5` 压缩下拿到最优 `TPOT` 和 `Throughput`，说明在较长上下文里它能把更短 cache 的 decode 优势体现出来；PyramidKV 在这组实验中没有表现出相对 SnapKV 的稳定优势，说明其分层预算策略是否有效，和模型规模、上下文长度以及预算分配方式都有关。

5. **FLOPs 的下降方向正确，但绝对幅度很小。**  
   两个数据集都呈现出“压缩比越高，FLOPs 越低”的趋势，但即使 `0.75` 压缩，FLOPs 下降也不到 `1%`。原因是这里使用的是 `pythia-70m`，模型本身较小，而且本实验只生成 `64` 个 token；总计算量仍主要由 prefill 和模型前馈部分占据，KV Cache 压缩节省的 decode 部分在总量中占比不高。

6. **当前实验中的加速幅度受到小模型设置限制。**  
   本实验使用的 `pythia-70m` 只有 6 层、hidden size 为 512，模型规模较小，KV Cache 相关计算在总计算量中的占比有限；同时速度测试只生成 `64` 个 token，压缩主要节省的 decode 开销还没有被充分放大。因此，虽然三种方法都按预期减少了 KV Cache 长度，但在当前配置下，FLOPs 和端到端速度的改善都较有限。若换用更大模型、更长上下文和更长生成长度，KV Cache 压缩带来的收益通常会更明显。
