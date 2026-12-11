# -*- coding: utf-8 -*-
"""HotpotQA Baseline 复现统一入口。

用法见 README.md。四种模式：prepro / train / test / demo。
"""

import sys
import torch

from config import Config


def main():
    config = Config.from_args()
    print("配置:", config)
    torch.manual_seed(config.seed)

    if config.mode == "prepro":
        from prepro import run_prepro
        run_prepro(config)
    elif config.mode == "train":
        from train import train
        train(config)
    elif config.mode == "test":
        from predict import predict
        predict(config)
        # 若指定 gold 文件，可直接评估
        if config.data_file:
            from evaluate import evaluate, fmt
            res = evaluate(config.prediction_file, config.data_file)
            print(fmt(res))
    elif config.mode == "demo":
        import subprocess
        subprocess.run([sys.executable, "smoke_test.py"])
    else:
        raise ValueError("未知模式: " + config.mode)


if __name__ == "__main__":
    main()
