# -*- coding: utf-8 -*-
"""预处理：读取原始数据 → 构建特征 → 构建词表/字符表 → 生成 GloVE 嵌入 → 落盘。

注意：必须先处理训练集，因为词表与词嵌入文件在训练集预处理时生成。
"""

import json
import os
import pickle

from data_utils import read_examples, example_to_feature, build_vocab, load_glove


def run_prepro(config):
    data_file = config.data_file
    if not data_file:
        raise ValueError("prepro 模式需要 --data_file 指定输入 json")

    os.makedirs(config.save_dir, exist_ok=True)
    examples = read_examples(data_file)
    features = [example_to_feature(ex, config) for ex in examples]

    vocab_path = os.path.join(config.save_dir, "vocab.json")
    if config.data_split == "train":
        vocab = build_vocab(features)
        vocab.save(vocab_path)
        print("词表已生成: {} (词 {} / 字符 {})".format(
            vocab_path, vocab.num_words, vocab.num_chars))

        glove_path = os.path.join(config.data_dir, "glove.6B.100d.txt")
        if os.path.exists(glove_path):
            matrix, hit = load_glove(glove_path, vocab, config.word_dim)
            emb_path = os.path.join(config.save_dir, "emb.npy")
            import numpy as np
            np.save(emb_path, matrix)
            print("词嵌入已生成: {} (命中 {} 词)".format(emb_path, hit))
        else:
            print("未找到 GloVE 文件 {}，跳过嵌入生成，将使用随机初始化。".format(glove_path))
    else:
        if not os.path.exists(vocab_path):
            raise FileNotFoundError("词表不存在，请先预处理训练集: " + vocab_path)
        print("开发集特征已构建: {} 条（复用训练集词表）".format(len(features)))

    feat_path = os.path.join(config.save_dir, "{}_features.pkl".format(config.data_split))
    if config.fullwiki:
        feat_path = os.path.join(config.save_dir, "{}_fullwiki_features.pkl".format(config.data_split))
    with open(feat_path, "wb") as fh:
        pickle.dump(features, fh)
    print("特征已保存: {} ({} 条)".format(feat_path, len(features)))
    return features
