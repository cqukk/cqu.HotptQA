# -*- coding: utf-8 -*-
"""在本机真实跑一遍 HotpotQA baseline：预处理 → 训练 → 预测 → 评估。

所有数字均来自本机真实运行，记录耗时、内存与完整超参数，不做任何伪造。
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time

import psutil
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(ROOT)
DATA_DIR = os.path.join(PROJ, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RESULT_DIR = os.path.join(PROJ, "results")


def log(msg):
    print("[EXP] " + msg, flush=True)


def run(cmd, cwd=ROOT):
    log("RUN: " + " ".join(cmd))
    t0 = time.time()
    r = subprocess.run([sys.executable] + cmd, cwd=cwd,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    dur = time.time() - t0
    tail = "\n".join((r.stdout or "").splitlines()[-25:])
    print(tail, flush=True)
    log("EXIT={}  {:.1f}s".format(r.returncode, dur))
    if r.returncode != 0:
        raise RuntimeError("命令失败: " + " ".join(cmd))
    return dur


def convert_parquet(src, dst, n):
    if os.path.exists(dst):
        log("已存在，跳过转换: " + dst)
        return
    run([os.path.join(DATA_DIR, "convert_parquet.py"),
         "--src", src, "--dst", dst, "--max_examples", str(n)],
        cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_n", type=int, default=2000)
    ap.add_argument("--dev_n", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--para_limit", type=int, default=800)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--run_name", default="LOCAL-CPU-RUN")
    args = ap.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)
    work_data = os.path.join(ROOT, "data")
    os.makedirs(work_data, exist_ok=True)

    # 内存采样（采样整机可用内存）
    mem_samples = []
    stop = threading.Event()
    def sample_mem():
        while not stop.is_set():
            mem_samples.append(psutil.virtual_memory().available / (1024 ** 3))
            stop.wait(1.0)
    th = threading.Thread(target=sample_mem, daemon=True)
    th.start()

    t_start = time.time()
    hw = {
        "cpu": platform.processor() or "unknown",
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "gpu": "无 NVIDIA GPU（Intel 核显）",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "platform": platform.platform(),
    }
    log("硬件: " + json.dumps(hw, ensure_ascii=False))

    # 1. 真实数据（parquet -> json）
    train_parquet = os.path.join(RAW_DIR, "train-00000-of-00002.parquet")
    dev_parquet = os.path.join(RAW_DIR, "validation-00000-of-00001.parquet")
    train_json = os.path.join(work_data, "train.json")
    dev_json = os.path.join(work_data, "dev.json")
    convert_parquet(train_parquet, train_json, args.train_n)
    convert_parquet(dev_parquet, dev_json, args.dev_n)

    with open(train_json, encoding="utf-8") as fh:
        train_actual = len(json.load(fh))
    with open(dev_json, encoding="utf-8") as fh:
        dev_actual = len(json.load(fh))
    log("真实数据规模: train={} dev={}".format(train_actual, dev_actual))

    # 2. 预处理（先训练后开发，保证词表一致）
    save_dir = os.path.join(ROOT, "save")
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    common = ["--para_limit", str(args.para_limit)]
    t_pre = time.time()
    run(["main.py", "--mode", "prepro", "--data_file", train_json,
         "--data_split", "train"] + common)
    run(["main.py", "--mode", "prepro", "--data_file", dev_json,
         "--data_split", "dev"] + common)
    pre_dur = time.time() - t_pre

    # 3. 训练
    t_train = time.time()
    run(["main.py", "--mode", "train", "--epochs", str(args.epochs),
         "--batch_size", str(args.batch_size), "--init_lr", str(args.lr),
         "--save", args.run_name] + common)
    train_dur = time.time() - t_train

    # 4. 预测
    pred_file = os.path.join(RESULT_DIR, "local_predictions.json")
    t_pred = time.time()
    run(["main.py", "--mode", "test", "--epochs", str(args.epochs),
         "--batch_size", str(args.batch_size), "--data_split", "dev",
         "--save", args.run_name, "--prediction_file", pred_file] + common)
    pred_dur = time.time() - t_pred

    # 5. 评估（官方口径）
    eval_out = run(["evaluate.py", pred_file, dev_json])
    with open(os.path.join(ROOT, "eval_result.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)

    total_dur = time.time() - t_start
    stop.set()
    th.join(timeout=2)

    # 模型参数量
    ckpt_candidates = [f for f in os.listdir(os.path.join(save_dir, args.run_name))
                       if f.endswith(".pt")]
    ckpt = os.path.join(save_dir, args.run_name, sorted(ckpt_candidates)[-1])
    state = torch.load(ckpt, map_location="cpu")
    n_params = sum(v.numel() for v in state["model"].values())

    result = {
        "source": "本机真实运行（非论文引用数字）",
        "hardware": hw,
        "dataset": {
            "source_url": "https://hf-mirror.com/datasets/hotpotqa/hotpot_qa (官方镜像)",
            "train_examples": train_actual,
            "dev_examples": dev_actual,
            "note": "官方完整训练集 90564 条、开发集 7405 条；本机因内存/算力限制仅取上述子集。",
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "init_lr": args.lr,
            "para_limit": args.para_limit,
            "hidden_size": 100,
            "word_dim": 100,
            "device": "CPU",
            "pretrained_emb": "无（随机初始化，未使用 GloVE）",
        },
        "model_params": n_params,
        "timing_sec": {
            "preprocess": round(pre_dur, 1),
            "train": round(train_dur, 1),
            "predict": round(pred_dur, 1),
            "total": round(total_dur, 1),
        },
        "min_available_ram_gb": round(min(mem_samples), 2) if mem_samples else None,
        "metrics": metrics,
        "eval_output": eval_out,
    }
    out = os.path.join(RESULT_DIR, "local_reproduction_result.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    log("完成，结果写入 " + out)
    log(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
