# -*- coding: utf-8 -*-
"""HotpotQA 评估：答案 EM/F1、支持事实 EM/F1、联合 Joint EM/F1。

评估口径与官方 hotpot_evaluate_v1.py 一致：
- EM: 规范化字符串精确匹配（取最高分）
- F1: token 级 unigram F1（取最高分）
- Sup: 支持事实按 (title, sent_id) 集合比较
- Joint EM: 答案 EM 与支持事实 EM 同时为 1
"""

import json
import re
import string
import sys
from collections import Counter


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    p_tokens = normalize_answer(prediction).split()
    g_tokens = normalize_answer(ground_truth).split()
    common = Counter(p_tokens) & Counter(g_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_tokens)
    recall = num_same / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


def em_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def _max_metric(pred, answers, metric):
    if isinstance(answers, str):
        answers = [answers]
    return max(metric(pred, a) for a in answers)


def sup_f1(pred_sp, gold_sp):
    """支持事实集合 F1。两者为 set of (title, sent_id)。"""
    pred = set(tuple(x) if not isinstance(x, str) else (x, 0) for x in pred_sp)
    gold = set(tuple(x) if not isinstance(x, str) else (x, 0) for x in gold_sp)
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    common = len(pred & gold)
    if common == 0:
        return 0.0
    p = common / len(pred)
    r = common / len(gold)
    return 2 * p * r / (p + r)


def evaluate(pred_file, gold_file):
    with open(pred_file, "r", encoding="utf-8") as fh:
        preds = json.load(fh)
    with open(gold_file, "r", encoding="utf-8") as fh:
        gold_raw = json.load(fh)
    golds = gold_raw if isinstance(gold_raw, list) else list(gold_raw.values())

    ans_em, ans_f1 = [], []
    sup_em, sup_f1s, joint_em, joint_f1 = [], [], [], []

    for g in golds:
        qid = g["_id"]
        if qid not in preds:
            continue
        pred = preds[qid]
        pred_ans = pred.get("answer", "")
        gold_ans = g["answer"]

        a_em = _max_metric(pred_ans, gold_ans, em_score)
        a_f1 = _max_metric(pred_ans, gold_ans, f1_score)

        # 支持事实
        gsp = g.get("supporting_facts", {})
        if isinstance(gsp, dict):
            gold_sp = list(zip(gsp.get("title", []), gsp.get("sent_id", [])))
        else:
            gold_sp = [tuple(x) for x in gsp]
        pred_sp_raw = pred.get("sp", [])
        pred_sp = [tuple(x) for x in pred_sp_raw] if pred_sp_raw else []

        s_f1 = sup_f1(pred_sp, gold_sp)
        pred_set = set(pred_sp)
        gold_set = set(gold_sp)
        s_em = 1.0 if pred_set == gold_set else 0.0

        ans_em.append(a_em); ans_f1.append(a_f1)
        sup_em.append(s_em); sup_f1s.append(s_f1)
        joint_em.append(1.0 if (a_em == 1.0 and s_em == 1.0) else 0.0)
        joint_f1.append(2 * a_f1 * s_f1 / (a_f1 + s_f1) if (a_f1 + s_f1) > 0 else 0.0)

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0.0

    result = {
        "count": len(ans_em),
        "answer": {"EM": avg(ans_em), "F1": avg(ans_f1)},
        "supporting_facts": {"EM": avg(sup_em), "F1": avg(sup_f1s)},
        "joint": {"EM": avg(joint_em), "F1": avg(joint_f1)},
    }
    return result


def fmt(result):
    a, s, j = result["answer"], result["supporting_facts"], result["joint"]
    return ("评估样本数: {count}\n"
            "答案      EM: {aEM:.2f}   F1: {aF1:.2f}\n"
            "支持事实  EM: {sEM:.2f}   F1: {sF1:.2f}\n"
            "联合      EM: {jEM:.2f}   F1: {jF1:.2f}").format(
        count=result["count"],
        aEM=100 * a["EM"], aF1=100 * a["F1"],
        sEM=100 * s["EM"], sF1=100 * s["F1"],
        jEM=100 * j["EM"], jF1=100 * j["F1"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python evaluate.py <prediction_file> <gold_file>")
        sys.exit(1)
    res = evaluate(sys.argv[1], sys.argv[2])
    print(fmt(res))
    with open("eval_result.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print("详细结果已写入 eval_result.json")
