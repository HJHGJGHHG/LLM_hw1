# LLM Classification Finetuning

基于 Gemma-2-9B 的 QLoRA 微调方案，用于 Kaggle [LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning) 竞赛。

## 任务目标

给定一个 prompt 和两个 LLM 的回复（response_a, response_b），预测人类偏好：winner_model_a / winner_model_b / winner_tie。本质是一个三分类任务，评估指标为 log_loss。

## 实现思路

### 模型架构

- 基座模型：Gemma-2-9B-IT（4-bit NF4 量化加载）
- 微调方式：QLoRA（r=16, alpha=32），目标模块为 q_proj / k_proj / v_proj / o_proj
- 分类头：`Gemma2ForSequenceClassification`（HuggingFace 原生 3-class 分类头）

### 训练策略

| 策略 | 说明 |
|------|------|
| 数据增强 | Swap Augmentation — 交换 response_a/b 并翻转标签，训练样本翻倍 |
| 外部数据 | 引入 `lmsys/chatbot_arena_conversations`（33k 样本）扩充训练集 |
| 多损失函数 | CE Loss + Pairwise Ranking Loss (α=0.3) + Tie Symmetry Loss (α=0.1) |
| 学习率 | Layer-wise LR Decay (decay_rate=0.9)，分类头独立 LR (3e-4) |
| 调度器 | Warmup (5%) → Hold (5%) → Cosine Decay |
| 正则化 | Label Smoothing (0.05), Weight Decay (0.01), Gradient Clipping (1.0) |
| 优化器 | AdamW 8-bit |
| 分布式 | 4×GPU DDP 训练 |

### 推理策略

- 双卡数据并行：两张 GPU 各加载一份模型，按奇偶索引分割数据并行推理
- Dynamic Batching：按序列长度排序后动态分组，控制 `max_len_in_batch × batch_count ≤ dynamic_max_tokens`
- TTA (Test-Time Augmentation)：交换 response_a/b 做第二次推理，加权融合（swap 0.55 / original 0.45）

## 核心难题

### 1. 显存限制下的大模型训练

Gemma-2-9B 全精度需要 ~36GB 显存，单卡无法容纳。解决方案：
- 4-bit NF4 量化将模型压缩至 ~5GB
- QLoRA 仅训练 LoRA 适配器参数（~0.5% 可训练参数）
- 4 卡 DDP 分摊 batch，有效 batch_size = 4×4 = 16

### 2. 三分类中 Tie 类别的建模

Tie 类别天然具有对称性（交换 A/B 后仍应为 Tie），但模型不一定学到这一点。解决方案：
- Tie Symmetry Loss：对 tie 样本，强制交换 A/B logits 后的分布与原分布一致（对称 KL 散度）
- Swap Augmentation：训练时随机交换 A/B 并翻转标签，隐式学习对称性

### 3. 偏好排序信号的利用

CE Loss 只关注正确类别的概率，忽略了 A>B / B>A 的排序关系。解决方案：
- Pairwise Ranking Loss：对非 tie 样本，要求 winner 的 logit 高于 loser（Margin Ranking Loss）
- 与 CE Loss 加权组合（α=0.3），既保证分类准确又强化排序信号

### 4. 推理效率优化

Kaggle 限制 2×T4 GPU、9 小时运行时间。解决方案：
- Dynamic Batching 避免短序列的 padding 浪费
- 双卡数据并行将吞吐量翻倍
- TTA 仅增加一倍推理时间但显著提升效果

## 实验结果

### 训练曲线

| Step | Eval Log Loss | Eval Accuracy |
|------|--------------|---------------|
| 500  | 0.9627 | 56.45% |
| 1000 | 0.9038 | 59.86% |
| 2000 | 0.8809 | 59.86% |
| 3500 | 0.8483 | 62.93% |
| 5000 | 0.8379 | 62.11% |
| 7500 | **0.8272** | 62.88% |
| 8648 (final) | 0.8273 | 62.77% |

- 最佳 eval log_loss：**0.8272**（Step 7500）
- 训练时长：~9.75 小时（4×GPU）
- 训练数据：36,412 样本（3,412 竞赛 + 33,000 外部），swap 增强后 69,182 样本

### 训练配置

```
Model: Gemma-2-9B-IT (4-bit NF4)
LoRA: r=16, alpha=32, target=[q,k,v,o]_proj
Max Length: 2048
Batch Size: 4 per device (effective 16)
Epochs: 2
LR: 1.5e-4 (LLRD decay=0.9)
```

## 项目结构

```
├── local_train/
│   ├── config.py              # 训练超参数配置
│   ├── data.py                # 数据集与 collator
│   ├── model.py               # 模型加载（备用 Gemma3 方案）
│   ├── trainer.py             # 自定义训练循环
│   ├── train_gemma2_qlora.py  # 主训练脚本（HF Trainer）
│   ├── train.py               # K-Fold 训练脚本
│   ├── utils.py               # 工具函数
│   ├── download_external.py   # 外部数据下载
│   ├── upload_to_kaggle.py    # 上传 adapter 到 Kaggle
│   └── accelerate_config.yaml # 分布式训练配置
├── inference-gemma-2-9b-4-bit-lora.ipynb  # Kaggle 推理 notebook
└── README.md
```

## 运行方式

### 训练

```bash
# 单次训练（推荐）
python -m local_train.train_gemma2_qlora \
    --data_path ./data/train.csv \
    --external_data_path ./data/external_arena.csv \
    --output_dir ./outputs \
    --max_length 2048 \
    --batch_size 4 \
    --n_epochs 2

# K-Fold 训练
accelerate launch --config_file local_train/accelerate_config.yaml \
    -m local_train.train --folds 0,1,2,3,4
```

### 推理

在 Kaggle Notebook 环境中运行 `inference-gemma-2-9b-4-bit-lora.ipynb`。
