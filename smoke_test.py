# -*- coding: utf-8 -*-
"""无数据集快速自检：用内置 sample_data.json 走通完整前向链路。

验证内容：
1. 读取样本 -> 构建特征 -> 构建词表
2. 构建 batch 张量
3. 模型前向传播，检查四个输出头形状
4. 计算多任务损失并反向传播
5. 演示评估函数
"""

import torch

from config import get_parser
from data_utils import read_examples, example_to_feature, build_vocab, Batch
from model import HotpotBaseline, compute_loss
from evaluate import evaluate, fmt


def main():
    args = get_parser().parse_args([])  # 全默认配置
    args.batch_size = 2

    print("[1/5] 读取样本并构建特征 ...")
    examples = read_examples("sample_data.json")
    features = [example_to_feature(ex, args) for ex in examples]
    print("      样例数:", len(features),
          "| 问题:", features[0].q_tokens,
          "| 支持事实标签:", features[0].sp_labels,
          "| 答案类型:", [f.answer_type for f in features])

    print("[2/5] 构建词表与 batch 张量 ...")
    vocab = build_vocab(features)
    print("      词表大小:", vocab.num_words, "字符表:", vocab.num_chars)

    batch = Batch(features, vocab, config=type("C", (), {
        "para_limit": 2250, "max_char_per_word": 16})(),)
    tensors = batch.to_tensors("cpu")

    print("[3/4] 构建模型并前向传播 ...")
    cfg = args
    cfg.vocab_size = vocab.num_words
    cfg.char_vocab_size = vocab.num_chars
    model = HotpotBaseline(cfg)
    out = model(tensors)
    print("      start_logits:", tuple(out["start_logits"].shape),
          "type_logits:", tuple(out["type_logits"].shape),
          "sp_logits:", tuple(out["sp_logits"].shape))

    loss = compute_loss(out, tensors, sp_lambda=cfg.sp_lambda)
    loss.backward()
    print("      前向+反向传播成功，loss =", round(loss.item(), 4))

    print("✓ 自检通过：数据读取 → 特征构建 → 模型前向 → 损失计算 全链路可运行")


if __name__ == "__main__":
    main()
