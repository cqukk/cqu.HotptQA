# -*- coding: utf-8 -*-
"""数据读取、分词、特征构建与词表管理。

对齐官方 hotpot/prepro.py 的核心思想：
把「问题 + 所有候选段落的所有句子」拼成一条扁平的上下文序列，
并为每个 token 记录它所属的句子编号；答案 span 与支持事实句子
都在这个扁平序列上定位。
"""

import json
import re
import string
from collections import Counter

try:
    import spacy
    _NLP = spacy.load("en", disable=["parser", "tagger", "ner", "lemmatizer", "attribute_ruler"])
except Exception:  # 没有 spaCy 模型时退化为正则分词，保证代码仍能跑
    _NLP = None


# ----------------------------------------------------------------------------
# 文本规范化与分词
# ----------------------------------------------------------------------------
def normalize_text(text):
    """SQuAD 风格规范化：去标点、统一空白、转小写。"""
    text = text.lower()
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    if _NLP is not None:
        return [t.text for t in _NLP.tokenize(text)]
    return text.split()


def normalize_tokens(text):
    return tokenize(normalize_text(text))


# ----------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------
class Example(object):
    """一条 HotpotQA 样本的规范化表示。"""

    def __init__(self, qid, question, answer, context_title, context_sentences,
                 sp_titles, sp_sent_ids, q_type="bridge", level="hard"):
        self.qid = qid
        self.question = question
        self.answer = answer
        self.context_title = context_title                 # list[str], 段落标题
        self.context_sentences = context_sentences         # list[list[str]], 每段句子列表
        self.sp_titles = sp_titles                          # 支持事实所在段落标题
        self.sp_sent_ids = sp_sent_ids                      # 支持事实句子编号
        self.q_type = q_type
        self.level = level


def read_examples(data_file, max_examples=None):
    """读取 HotpotQA JSON（支持 v1 的 dict 结构与 v1.1 的 list 结构）。"""
    with open(data_file, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict):
        records = list(raw.values())
    else:
        records = raw
    if max_examples:
        records = records[:max_examples]

    examples = []
    for rec in records:
        ctx = rec["context"]
        # v1.1: {"title":[...], "sentences":[[...],...]}
        titles = ctx["title"] if isinstance(ctx, dict) else [t for t, _ in ctx]
        sentences = ctx["sentences"] if isinstance(ctx, dict) else [s for _, s in ctx]
        sp = rec.get("supporting_facts", {})
        if isinstance(sp, dict):
            sp_titles = sp.get("title", [])
            sp_sent_ids = sp.get("sent_id", [])
        else:  # v1.0 list 形式 [[title, sent_id], ...]
            sp_titles = [x[0] for x in sp]
            sp_sent_ids = [x[1] for x in sp]

        examples.append(Example(
            qid=rec["_id"],
            question=rec["question"],
            answer=rec["answer"],
            context_title=titles,
            context_sentences=sentences,
            sp_titles=sp_titles,
            sp_sent_ids=sp_sent_ids,
            q_type=rec.get("type", "bridge"),
            level=rec.get("level", "hard"),
        ))
    return examples


# ----------------------------------------------------------------------------
# 特征构建
# ----------------------------------------------------------------------------
class Feature(object):
    """一条样本转换后的数值特征。"""

    def __init__(self, qid, q_tokens, c_tokens, sent_ids,
                 ans_start, ans_end, ans_text, sp_labels, answer_type,
                 q_type, level, sent_meta=None):
        self.qid = qid
        self.q_tokens = q_tokens
        self.c_tokens = c_tokens
        self.sent_ids = sent_ids          # 每个 context token 所属句子编号
        self.ans_start = ans_start        # 扁平 context 中答案起始位置（-1 表示无 span）
        self.ans_end = ans_end
        self.ans_text = ans_text
        self.sp_labels = sp_labels        # list[int], 每个句子是否支持事实
        self.answer_type = answer_type    # 0=span, 1=yes, 2=no
        self.q_type = q_type
        self.level = level
        self.sent_meta = sent_meta or []  # list[(title, local_sent_id)]，每个句子对应标题与原句编号


def _flatten_context(example, para_limit, sent_limit):
    """把段落的句子按顺序拼成一条 token 序列，返回 (tokens, sent_ids, per_sent_tokens)。"""
    tokens, sent_ids, per_sent = [], [], []
    sent_idx = 0
    for sents in example.context_sentences:
        for sent in sents:
            toks = normalize_tokens(sent)[:sent_limit]
            per_sent.append(toks)
            for t in toks:
                tokens.append(t)
                sent_ids.append(sent_idx)
            sent_idx += 1
        if len(tokens) >= para_limit:
            break
    return tokens[:para_limit], sent_ids[:para_limit], per_sent


def _locate_answer(example, flat_tokens, per_sent, sent_id_set):
    """在扁平序列中定位答案 span。yes/no 直接判定类型。"""
    ans_norm = normalize_tokens(example.answer)
    ans_lower = example.answer.strip().lower()

    if ans_lower in ("yes", "no"):
        return (1 if ans_lower == "yes" else 2), -1, -1, example.answer

    # 在支持事实句子里优先查找，再在全体里查找（用规范化 token 序列匹配）
    def find_span(token_lists):
        for toks in token_lists:
            n = len(ans_norm)
            if n == 0:
                continue
            for i in range(len(toks) - n + 1):
                if toks[i:i + n] == ans_norm:
                    return i
        return None

    # 计算 offset，便于定位全局位置
    offsets, pos = [], 0
    for toks in per_sent:
        offsets.append(pos)
        pos += len(toks)

    target_lists = [per_sent[i] for i in sorted(sent_id_set) if i < len(per_sent)]
    found = find_span(target_lists)
    if found is None:
        found = find_span(per_sent)

    if found is None:  # 兜底：标成 span 但位置落在开头
        return 0, 0, max(0, min(len(ans_norm), len(flat_tokens)) - 1), example.answer

    # found 是某句内的相对位置，需要换算到全局。重新扫一遍确定所属句。
    for si, toks in enumerate(per_sent):
        if si in sent_id_set or True:
            n = len(ans_norm)
            for i in range(len(toks) - n + 1):
                if toks[i:i + n] == ans_norm:
                    start = offsets[si] + i
                    return 0, start, start + n - 1, example.answer
    return 0, 0, 0, example.answer


def example_to_feature(example, config):
    q_tokens = normalize_tokens(example.question)[:config.ques_limit]
    c_tokens, sent_ids, per_sent = _flatten_context(
        example, config.para_limit, config.sent_limit)
    if not c_tokens:
        c_tokens, sent_ids, per_sent = ["<pad>"], [0], [["<pad>"]]

    # 支持事实句子编号集合：把 (title, sent_id) 映射到扁平句子序号
    sent_id_set = set()
    flat_sent_no = 0
    title_sent_start = {}
    sent_meta = []  # 每个扁平句子 -> (title, 原句编号)
    for pi, sents in enumerate(example.context_sentences):
        title = example.context_title[pi]
        title_sent_start[title] = flat_sent_no
        for li in range(len(sents)):
            sent_meta.append((title, li))
        flat_sent_no += len(sents)
    for title, sid in zip(example.sp_titles, example.sp_sent_ids):
        base = title_sent_start.get(title, 0)
        sent_id_set.add(base + int(sid))

    num_sents = max(sent_ids) + 1 if sent_ids else 1
    sp_labels = [1 if i in sent_id_set else 0 for i in range(num_sents)]

    ans_type, start, end, ans_text = _locate_answer(example, c_tokens, per_sent, sent_id_set)

    return Feature(
        qid=example.qid,
        q_tokens=q_tokens,
        c_tokens=c_tokens,
        sent_ids=sent_ids,
        ans_start=start,
        ans_end=end,
        ans_text=ans_text,
        sp_labels=sp_labels,
        answer_type=ans_type,
        q_type=example.q_type,
        level=example.level,
        sent_meta=sent_meta,
    )


# ----------------------------------------------------------------------------
# 词表
# ----------------------------------------------------------------------------
class Vocab(object):
    def __init__(self):
        self.word2id = {"<pad>": 0, "<unk>": 1}
        self.id2word = {0: "<pad>", 1: "<unk>"}
        self.char2id = {"<pad>": 0, "<unk>": 1}
        self.id2char = {0: "<pad>", 1: "<unk>"}

    def add_tokens(self, tokens):
        for tok in tokens:
            if tok not in self.word2id:
                idx = len(self.word2id)
                self.word2id[tok] = idx
                self.id2word[idx] = tok
            for ch in tok:
                if ch not in self.char2id:
                    idx = len(self.char2id)
                    self.char2id[ch] = idx
                    self.id2char[idx] = ch

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"word2id": self.word2id, "char2id": self.char2id}, fh,
                      ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        v = cls()
        v.word2id = data["word2id"]
        v.id2word = {int(idx): word for word, idx in v.word2id.items()}
        v.char2id = data["char2id"]
        v.id2char = {int(idx): ch for ch, idx in v.char2id.items()}
        return v

    @property
    def num_words(self):
        return len(self.word2id)

    @property
    def num_chars(self):
        return len(self.char2id)


def build_vocab(features):
    vocab = Vocab()
    for f in features:
        vocab.add_tokens(f.q_tokens)
        vocab.add_tokens(f.c_tokens)
    # 补上答案类型特殊词，保证 yes/no 可被编码
    vocab.add_tokens(["yes", "no"])
    return vocab


def load_glove(glove_path, vocab, word_dim):
    """读取 GloVE，按词表顺序返回嵌入矩阵。"""
    import numpy as np
    vectors = {}
    with open(glove_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip().split(" ")
            if len(parts) < word_dim + 1:
                continue
            word = parts[0]
            if word in vocab.word2id:
                vectors[word] = np.asarray(parts[1:word_dim + 1], dtype="float32")

    rng = np.random.RandomState(1234)
    matrix = rng.uniform(-0.25, 0.25, (vocab.num_words, word_dim)).astype("float32")
    matrix[vocab.word2id["<pad>"]] = 0.0
    hit = 0
    for word, idx in vocab.word2id.items():
        if word in vectors:
            matrix[idx] = vectors[word]
            hit += 1
    return matrix, hit


# ----------------------------------------------------------------------------
# Batch
# ----------------------------------------------------------------------------
class Batch(object):
    def __init__(self, features, vocab, config, embedding=None):
        import numpy as np
        self.features = features
        self.size = len(features)
        self.max_q = max(len(f.q_tokens) for f in features)
        self.max_c = min(config.para_limit, max(len(f.c_tokens) for f in features))
        self.max_sent = max(len(f.sp_labels) for f in features)

        self.q_ids = np.zeros((self.size, self.max_q), dtype="int64")
        self.c_ids = np.zeros((self.size, self.max_c), dtype="int64")
        self.sent_ids = np.zeros((self.size, self.max_c), dtype="int64")
        self.q_mask = np.zeros((self.size, self.max_q), dtype="float32")
        self.c_mask = np.zeros((self.size, self.max_c), dtype="float32")
        self.ans_start = np.zeros(self.size, dtype="int64")
        self.ans_end = np.zeros(self.size, dtype="int64")
        self.ans_type = np.zeros(self.size, dtype="int64")
        self.sp_labels = np.zeros((self.size, self.max_sent), dtype="float32")
        self.sp_mask = np.zeros((self.size, self.max_sent), dtype="float32")

        self.q_char = np.zeros((self.size, self.max_q, config.max_char_per_word), dtype="int64")
        self.c_char = np.zeros((self.size, self.max_c, config.max_char_per_word), dtype="int64")

        for i, f in enumerate(features):
            self.q_ids[i, :len(f.q_tokens)] = [vocab.word2id.get(t, 1) for t in f.q_tokens]
            c_len = min(len(f.c_tokens), self.max_c)
            self.c_ids[i, :c_len] = [vocab.word2id.get(t, 1) for t in f.c_tokens[:c_len]]
            self.sent_ids[i, :c_len] = f.sent_ids[:c_len]
            self.q_mask[i, :len(f.q_tokens)] = 1.0
            self.c_mask[i, :c_len] = 1.0
            self.ans_start[i] = min(f.ans_start, self.max_c - 1)
            self.ans_end[i] = min(f.ans_end, self.max_c - 1)
            self.ans_type[i] = f.answer_type
            n = len(f.sp_labels)
            self.sp_labels[i, :n] = f.sp_labels
            self.sp_mask[i, :n] = 1.0

            for j, tok in enumerate(f.q_tokens[:self.max_q]):
                self.q_char[i, j, :] = self._char_ids(tok, vocab, config.max_char_per_word)
            for j, tok in enumerate(f.c_tokens[:self.max_c]):
                self.c_char[i, j, :] = self._char_ids(tok, vocab, config.max_char_per_word)

    @staticmethod
    def _char_ids(token, vocab, max_char):
        import numpy as np
        ids = [vocab.char2id.get(ch, 1) for ch in token[:max_char]]
        ids += [0] * (max_char - len(ids))
        return ids

    def to_tensors(self, device="cpu"):
        import torch
        names = ["q_ids", "c_ids", "sent_ids", "q_mask", "c_mask", "ans_start",
                 "ans_end", "ans_type", "sp_labels", "sp_mask", "q_char", "c_char"]
        return {n: torch.tensor(getattr(self, n), device=device) for n in names}


def iterate_batches(features, vocab, config, batch_size, shuffle=False, seed=1234):
    """生成器：按 batch_size 切分特征。"""
    import random
    idx = list(range(len(features)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for start in range(0, len(idx), batch_size):
        subset = [features[i] for i in idx[start:start + batch_size]]
        yield Batch(subset, vocab, config)
