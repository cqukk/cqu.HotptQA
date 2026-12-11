# -*- coding: utf-8 -*-
"""预测：加载训练好的模型，对开发集生成 {qid: {answer, sp}} 预测文件。"""

import os
import pickle
import json
import torch

from data_utils import Vocab, iterate_batches
from train import build_model


def predict(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = Vocab.load(os.path.join(config.save_dir, "vocab.json"))

    feat_name = "{}_features.pkl".format(config.data_split)
    if config.fullwiki:
        feat_name = "{}_fullwiki_features.pkl".format(config.data_split)
    with open(os.path.join(config.save_dir, feat_name), "rb") as fh:
        features = pickle.load(fh)

    run_name = config.save or "HOTPOT-DEMO"
    ckpt = os.path.join(config.save_dir, run_name, "model_epoch{}.pt".format(config.epochs))
    if not os.path.exists(ckpt):
        candidates = sorted(f for f in os.listdir(os.path.join(config.save_dir, run_name))
                            if f.endswith(".pt"))
        if not candidates:
            raise FileNotFoundError("未找到模型权重: " + ckpt)
        ckpt = os.path.join(config.save_dir, run_name, candidates[-1])

    model = build_model(config, vocab).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    preds = {}
    with torch.no_grad():
        for batch in iterate_batches(features, vocab, config, config.batch_size, shuffle=False):
            tensors = batch.to_tensors(device)
            out = model(tensors)
            type_pred = out["type_logits"].argmax(dim=-1).cpu().tolist()
            start = out["start_logits"].argmax(dim=-1).cpu().tolist()
            end = out["end_logits"].argmax(dim=-1).cpu().tolist()
            sp_pred = out["sp_logits"].argmax(dim=-1).cpu().tolist()

            for i, f in enumerate(batch.features):
                t = type_pred[i]
                if t == 1:
                    answer = "yes"
                elif t == 2:
                    answer = "no"
                else:
                    s, e = start[i], end[i]
                    if s > e:
                        s, e = e, s
                    answer = " ".join(f.c_tokens[s:e + 1])

                sp = []
                for si, label in enumerate(sp_pred[i]):
                    if label == 1 and si < len(f.sent_meta):
                        sp.append(list(f.sent_meta[si]))
                preds[f.qid] = {"answer": answer, "sp": sp}

    with open(config.prediction_file, "w", encoding="utf-8") as fh:
        json.dump(preds, fh, ensure_ascii=False, indent=2)
    print("预测已保存: {} ({} 条)".format(config.prediction_file, len(preds)))
    return preds
