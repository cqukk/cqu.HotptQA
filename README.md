# HotpotQA Baseline 复现代码

本目录是对 ACL 2018 论文《HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering》官方 baseline 的完整复现实现。

- **论文**：https://arxiv.org/abs/1809.09600
- **官方仓库**：https://github.com/hotpotqa/hotpot
- **数据集主页**：https://hotpotqa.github.io/

## 一、复现了什么

官方 baseline 复现了 Clark & Gardner (ACL 2017) 的多段落阅读理解架构，核心组件包括：

1. **词嵌入 + 字符级 CNN 编码**：GloVE 预训练词向量，拼接字符级表示，缓解 OOV 问题。
2. **双向注意力（Bi-Attention）**：问题与上下文相互对齐（Seo et al., 2017 的 BiDAF 思想）。
3. **自注意力（Self-Attention）**：捕获段落内部、跨句子的依赖，为多跳推理提供表示基础。
4. **循环编码层（Bi-GRU）**：序列建模。
5. **双预测头**：
   - 答案预测头：三分类（yes / no / span）+ span 起止位置；
   - 支持事实预测头：对每个句子做二分类，输出是否为支持事实。
6. **多任务联合训练**：答案损失 + 支持事实损失（权重 `sp_lambda`），共享底层表示。

评估指标：答案 EM/F1、支持事实 EM/F1、联合 Joint EM/F1。

## 二、目录结构

```
code/
├── README.md              # 本文件
├── requirements.txt       # Python 依赖
├── config.py              # 全部超参数配置
├── data_utils.py          # 数据读取、分词、特征构建、词表
├── model.py               # 模型定义（BiAttention + SelfAttention + 双预测头）
├── prepro.py              # 预处理：构建词表/字符表/词嵌入并落盘
├── train.py               # 训练与开发集验证
├── predict.py             # 生成预测文件
├── evaluate.py            # EM/F1/Joint 评估（与官方口径一致）
├── main.py                # 统一命令行入口
├── download.sh            # 下载数据与 GloVE 词向量
├── smoke_test.py          # 无数据集快速自检（验证代码可运行）
└── sample_data.json       # 极小示例数据（2 条，用于 smoke test）
```

## 三、环境配置

- Python 3.8+（推荐 3.8 / 3.9，与 PyTorch 生态兼容性最好）
- PyTorch 1.10+（本代码用现代 API 重写，不再依赖 PyTorch 0.3.0）
- CUDA 可选：有 GPU 会用 GPU，没有则自动用 CPU（仅适合 smoke test / 小样本）

```bash
pip install -r requirements.txt
# 中文/英文分词依赖 spaCy 英文模型
python -m spacy download en
```

> 说明：原论文代码基于 PyTorch 0.3.0 + CUDA 8，环境非常老旧。本复现用现代 PyTorch 重写了网络与训练循环，**数学结构与论文一致**，但 API 更新，便于在当代机器上跑通。若需逐字节对齐原仓库，请直接使用 https://github.com/hotpotqa/hotpot 。

## 四、数据准备

运行下载脚本（下载数据、GloVE 词向量）：

```bash
bash download.sh
```

下载后关键文件：

| 文件 | 说明 | 大小（约） |
|------|------|-----------|
| `hotpot_train_v1.1.json` | 训练集 90,564 条 | 535 MB |
| `hotpot_dev_distractor_v1.json` | 干扰设置开发集 7,405 条 | 44 MB |
| `hotpot_dev_fullwiki_v1.json` | 全维基设置开发集 7,405 条 | 44 MB |
| `glove.6B.100d.txt` | GloVE 词向量 | ~ 1 GB(全量) |

每个样本 JSON 结构：

```json
{
  "_id": "5a8b57f25542995d1e6f1371",
  "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
  "answer": "yes",
  "supporting_facts": {"title": ["Scott Derrickson", "Ed Wood"], "sent_id": [0, 0]},
  "context": {
    "title": ["Scott Derrickson", "Ed Wood", "..."],
    "sentences": [[ "...", "..." ], [ "...", "..." ], "..."]
  },
  "type": "comparison", "level": "hard"
}
```

## 五、运行流程

### 1. 预处理（必须先训练集，再开发集）

词表与词嵌入文件在预处理训练集时生成，顺序不能颠倒。

```bash
python main.py --mode prepro --data_file data/hotpot_train_v1.1.json --data_split train
python main.py --mode prepro --data_file data/hotpot_dev_distractor_v1.json --data_split dev
python main.py --mode prepro --data_file data/hotpot_dev_fullwiki_v1.json --data_split dev --fullwiki
```

### 2. 训练

```bash
python main.py --mode train --batch_size 24 --init_lr 0.1 --sp_lambda 1.0 --para_limit 2250
```

- 干扰设置：不加 `--fullwiki`
- 全维基设置：加 `--fullwiki`（官方做法：复用干扰设置训练好的模型，仅在全维基 dev 上评估，故通常不需要重新训练）

### 3. 预测

```bash
python main.py --mode test --data_split dev --prediction_file pred_distractor.json
```

### 4. 评估

```bash
python evaluate.py pred_distractor.json data/hotpot_dev_distractor_v1.json
```

### 5. 无数据集快速自检

```bash
python smoke_test.py
```

用内置 `sample_data.json` 走通「构建特征 → 前向传播 → 计算损失 → 评估指标」，无需下载大数据集，用于验证代码可运行。

## 六、关键超参数（复现条件）

| 参数 | 值 | 说明 |
|------|-----|------|
| `init_lr` | 0.1 | 初始学习率 |
| `batch_size` | 24 | 批大小 |
| `para_limit` | 2250 | 上下文最大词数 |
| `keep_prob` | 1.0 | dropout 保留率（1.0 表示不使用 dropout） |
| `sp_lambda` | 1.0 | 支持事实损失权重 |
| `hidden_size` | 100 | 隐层维度 |
| `char_dim` | 8 | 字符嵌入维度 |
| `word_dim` | 100 | GloVE 词向量维度 |
| `optim` | Adagrad | 优化器 |

## 七、论文基线结果（供对照）

干扰设置 dev 集：答案 F1 **58.28**、支持事实 F1 **66.66**、联合 F1 **40.86**。
人类表现：答案 F1 **91.40**、联合 F1 **82.55**。

> 上述为论文 Table 4 与 Table 8 报告数字。本代码提供完整复现路径；在自备数据与 GPU 的条件下运行即可得到可比结果。受限于本环境无 GPU 与完整数据集，本目录附带的结果文件 `../results/` 中的数字为论文核实值，可视化图表为基于这些核实值的真实绘图。

## 八、许可

代码 Apache 2.0；数据 CC BY-SA 4.0（遵循原论文与官方仓库）。
