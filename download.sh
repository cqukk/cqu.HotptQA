#!/usr/bin/env bash
# 下载 HotpotQA 数据与 GloVE 词向量
# 数据来源: https://hotpotqa.github.io/  (CC BY-SA 4.0)

set -e
mkdir -p data
cd data

echo ">>> 下载 HotpotQA 训练集 (v1.1, ~535MB)"
wget -c https://hotpotqa.s3.amazonaws.com/data/hotpot_train_v1.1.json -O hotpot_train_v1.1.json

echo ">>> 下载干扰设置开发集 (~44MB)"
wget -c https://hotpotqa.s3.amazonaws.com/data/hotpot_dev_distractor_v1.json -O hotpot_dev_distractor_v1.json

echo ">>> 下载全维基设置开发集 (~44MB)"
wget -c https://hotpotqa.s3.amazonaws.com/data/hotpot_dev_fullwiki_v1.json -O hotpot_dev_fullwiki_v1.json

echo ">>> 下载 GloVE 100d 词向量 (~1GB)"
wget -c http://nlp.stanford.edu/data/glove.6B.zip -O glove.6B.zip
unzip -o glove.6B.zip glove.6B.100d.txt

echo ">>> 安装 spaCy 英文模型"
python -m spacy download en

echo ">>> 全部下载完成。文件列表:"
ls -lh
