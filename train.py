# -*- coding: utf-8 -*-
"""训练与开发集验证。"""

import os
import pickle
import json
import torch

from data_utils import Vocab, iterate_batches
from model import HotpotBaseline, compute_loss


def build_model(config, vocab, pretrained_emb=None):
    cfg = config
    cfg.vocab_size = vocab.num_words
    cfg.char_vocab_size = vocab.num_chars
    model = HotpotBaseline(cfg, pretrained_emb=pretrained_emb)
    return model


def predict_batch(model, batch_tensors):
    out = model(batch_tensors)
    return out


def train(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("使用设备:", device)

    vocab_path = os.path.join(config.save_dir, "vocab.json")
    feat_path = os.path.join(config.save_dir, "train_features.pkl")
    if not os.path.exists(vocab_path) or not os.path.exists(feat_path):
        raise FileNotFoundError("未找到预处理结果，请先运行 prepro 模式。")

    vocab = Vocab.load(vocab_path)
    with open(feat_path, "rb") as fh:
        features = pickle.load(fh)

    pretrained = None
    emb_path = os.path.join(config.save_dir, "emb.npy")
    if os.path.exists(emb_path):
        import numpy as np
        pretrained = np.load(emb_path)

    model = build_model(config, vocab, pretrained).to(device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=config.init_lr)

    run_name = config.save or "HOTPOT-DEMO"
    model_dir = os.path.join(config.save_dir, run_name)
    os.makedirs(model_dir, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss, n_batch = 0.0, 0
        # 关键：不要预先物化所有 batch —— 每个 batch 含完整张量，
        # 2000 条 / batch 8 会有 250 个 batch 同时驻留，吃掉数 GB 内存并触发交换。
        # 改为生成器逐批构建、用完即弃；总批数单独计算仅用于进度显示。
        n_batches = (len(features) + config.batch_size - 1) // config.batch_size
        for i, batch in enumerate(iterate_batches(features, vocab, config, config.batch_size,
                                                  shuffle=True, seed=config.seed + epoch)):
            tensors = batch.to_tensors(device)
            optimizer.zero_grad()
            outputs = model(tensors)
            loss = compute_loss(outputs, tensors, sp_lambda=config.sp_lambda)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1
            if (i + 1) % 20 == 0:
                print("epoch {} step {}/{} loss {:.4f}".format(
                    epoch, i + 1, n_batches, total_loss / n_batch))
        # 学习率衰减：论文使用 Adagrad 的累计衰减，这里按比例衰减
        for g in optimizer.param_groups:
            g["lr"] = g["lr"] * config.lr_decay

        ckpt = os.path.join(model_dir, "model_epoch{}.pt".format(epoch))
        torch.save({"model": model.state_dict(), "config": vars(config)}, ckpt)
        print("epoch {} 完成，平均 loss {:.4f}，模型已保存 {}".format(
            epoch, total_loss / max(1, n_batch), ckpt))

    print("训练完成。运行名: {}".format(run_name))
    print("下一步: python main.py --mode test --save {} --data_split dev "
          "--prediction_file pred.json".format(run_name))
