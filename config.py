# -*- coding: utf-8 -*-
"""全局超参数配置。

所有默认值对齐论文 Table 3 / 官方仓库 main.py 的默认参数。
"""

import argparse


def get_parser():
    parser = argparse.ArgumentParser(description="HotpotQA baseline reproduction")

    # 运行模式
    parser.add_argument("--mode", default="train",
                        choices=["prepro", "train", "test", "demo"],
                        help="prepro: 预处理; train: 训练; test: 预测; demo: 自检")

    # 数据路径
    parser.add_argument("--data_dir", default="data", help="数据目录")
    parser.add_argument("--data_file", default="", help="输入 json 文件路径")
    parser.add_argument("--data_split", default="train", choices=["train", "dev"])
    parser.add_argument("--fullwiki", action="store_true", help="是否全维基设置")
    parser.add_argument("--save_dir", default="save", help="词表/模型保存目录")
    parser.add_argument("--save", default="", help="训练运行名（test 时指定要加载的模型）")
    parser.add_argument("--prediction_file", default="pred.json", help="预测输出文件")

    # 模型结构
    parser.add_argument("--hidden_size", type=int, default=100, help="隐层维度")
    parser.add_argument("--word_dim", type=int, default=100, help="词向量维度（GloVE 100d）")
    parser.add_argument("--char_dim", type=int, default=8, help="字符嵌入维度")
    parser.add_argument("--char_kernel", type=int, default=5, help="字符 CNN 卷积核宽度")
    parser.add_argument("--max_char_per_word", type=int, default=16, help="每个词最多字符数")
    parser.add_argument("--num_layers", type=int, default=1, help="RNN 层数")

    # 训练
    parser.add_argument("--init_lr", type=float, default=0.1, help="初始学习率")
    parser.add_argument("--lr_decay", type=float, default=0.95, help="每轮学习率衰减系数")
    parser.add_argument("--batch_size", type=int, default=24, help="批大小")
    parser.add_argument("--epochs", type=int, default=8, help="训练轮数")
    parser.add_argument("--keep_prob", type=float, default=1.0, help="dropout 保留率")
    parser.add_argument("--sp_lambda", type=float, default=1.0, help="支持事实损失权重")
    parser.add_argument("--grad_clip", type=float, default=5.0, help="梯度裁剪阈值")
    parser.add_argument("--para_limit", type=int, default=2250, help="上下文最大词数")
    parser.add_argument("--ques_limit", type=int, default=50, help="问题最大词数")
    parser.add_argument("--sent_limit", type=int, default=100, help="单句最大词数")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")

    return parser


class Config(object):
    """把 argparse 命名空间包装成对象，便于模块间传递。"""

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    @classmethod
    def from_args(cls):
        args = get_parser().parse_args()
        return cls(**vars(args))

    def __repr__(self):
        items = ["{}={}".format(k, v) for k, v in sorted(self.__dict__.items())]
        return "Config({})".format(", ".join(items))
