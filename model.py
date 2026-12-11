# -*- coding: utf-8 -*-
"""HotpotQA Baseline 模型。

结构忠实还原论文第 5 节 / Clark & Gardner (2017)：
    word embedding + char-CNN
    -> BiAttention (question <-> context)
    -> SelfAttention (context 内部跨句依赖)
    -> BiGRU 编码层
    -> 答案头: 三分类(span/yes/no) + span 起止
    -> 支持事实头: 逐句二分类
多任务联合损失 = span/type 损失 + sp_lambda * 支持事实损失。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_softmax(scores, mask, dim=-1):
    """在 mask 为 0 的位置填入极小值后再 softmax。"""
    scores = scores.masked_fill(mask == 0, -1e7)
    return F.softmax(scores, dim=dim)


class CharCNN(nn.Module):
    """字符级 CNN，把每个词的字符序列编码成一个 char_dim 向量。"""

    def __init__(self, num_chars, char_dim, kernel=5, max_char=16):
        super(CharCNN, self).__init__()
        self.embedding = nn.Embedding(num_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, char_dim, kernel_size=kernel,
                              padding=kernel // 2)
        self.max_char = max_char

    def forward(self, char_ids):
        # char_ids: (batch, seq_len, max_char)
        b, s, c = char_ids.size()
        emb = self.embedding(char_ids.view(b * s, c))          # (b*s, c, char_dim)
        emb = emb.transpose(1, 2)                              # (b*s, char_dim, c)
        conv = torch.relu(self.conv(emb))
        pooled = conv.max(dim=2).values                        # (b*s, char_dim)
        return pooled.view(b, s, -1)


class BiAttention(nn.Module):
    """双向注意力层（BiDAF 风格）。

    对每个上下文 token，计算它对每个问题 token 的注意力（C2Q），
    以及每个问题 token 对所有上下文 token 的注意力（Q2C），
    将两者与原始上下文表示拼接。
    """

    def __init__(self, hidden_size):
        super(BiAttention, self).__init__()
        self.hidden_size = hidden_size
        # 输入是 [c; q]，各 2*hidden_size 维，共 4*hidden_size
        self.W = nn.Linear(4 * hidden_size, 1, bias=False)

    def forward(self, c, q, c_mask, q_mask):
        # c: (b, nc, 2h), q: (b, nq, 2h)
        b, nc, d = c.size()
        nq = q.size(1)
        # 相似度矩阵: (b, nc, nq)
        c_exp = c.unsqueeze(2).expand(b, nc, nq, d)
        q_exp = q.unsqueeze(1).expand(b, nc, nq, d)
        sim = self.W(torch.cat([c_exp, q_exp], dim=-1)).squeeze(-1)

        q_mask_exp = q_mask.unsqueeze(1).expand(b, nc, nq)
        c_mask_exp = c_mask.unsqueeze(2).expand(b, nc, nq)

        # C2Q: 上下文 token 对问题的注意力
        a = masked_softmax(sim, q_mask_exp, dim=2)             # (b, nc, nq)
        c2q = torch.bmm(a, q)                                   # (b, nc, 2h)

        # Q2C: 问题 token 对上下文的注意力（取上下文加权和）
        b_att = masked_softmax(sim, c_mask_exp, dim=1)          # (b, nc, nq)
        q2c = torch.bmm(b_att.transpose(1, 2), c)              # (b, nq, 2h)
        q2c = q2c.max(dim=1).values.unsqueeze(1).expand(b, nc, 2 * self.hidden_size)

        return torch.cat([c, c2q, c * c2q, c * q2c], dim=-1)   # (b, nc, 8h)


class SelfAttention(nn.Module):
    """自注意力层：捕获上下文内部（跨句子）的依赖关系。"""

    def __init__(self, hidden_size):
        super(SelfAttention, self).__init__()
        self.att = BiAttention(hidden_size)

    def forward(self, x, mask):
        return self.att(x, x, mask, mask)


class HotpotBaseline(nn.Module):
    def __init__(self, config, pretrained_emb=None):
        super(HotpotBaseline, self).__init__()
        self.config = config
        h = config.hidden_size
        self.hidden_size = h
        wd = config.word_dim
        cd = config.char_dim

        self.word_emb = nn.Embedding(config.vocab_size, wd, padding_idx=0)
        if pretrained_emb is not None:
            self.word_emb.weight.data.copy_(torch.as_tensor(pretrained_emb))
            self.word_emb.weight.requires_grad = True  # 微调
        self.char_cnn = CharCNN(config.char_vocab_size, cd, config.char_kernel,
                                config.max_char_per_word)

        # 嵌入投影到 2h
        self.q_proj = nn.Linear(wd + cd, 2 * h)
        self.c_proj = nn.Linear(wd + cd, 2 * h)

        self.bi_attn = BiAttention(h)
        self.proj_after_attn = nn.Linear(8 * h, 2 * h)
        self.self_attn = SelfAttention(h)
        self.proj_after_self = nn.Linear(8 * h, 2 * h)

        self.context_gru = nn.GRU(2 * h, h, num_layers=config.num_layers,
                                  batch_first=True, bidirectional=True)
        self.q_gru = nn.GRU(2 * h, h, num_layers=config.num_layers,
                            batch_first=True, bidirectional=True)

        # 答案头：span 起止 + 三分类
        self.span_start = nn.Linear(2 * h, 1)
        self.span_end = nn.Linear(2 * h, 1)
        self.ans_type = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.ReLU(),
                                      nn.Linear(2 * h, 3))
        # 支持事实头：逐句二分类（用句子首末 token 表示拼接）
        self.sp_head = nn.Sequential(nn.Linear(4 * h, 2 * h), nn.ReLU(),
                                     nn.Linear(2 * h, 2))

        self.dropout = nn.Dropout(1.0 - config.keep_prob)

    def forward(self, batch):
        q_ids, c_ids = batch["q_ids"], batch["c_ids"]
        q_mask, c_mask = batch["q_mask"], batch["c_mask"]
        q_char, c_char = batch["q_char"], batch["c_char"]
        sent_ids = batch["sent_ids"]

        q_emb = torch.cat([self.word_emb(q_ids), self.char_cnn(q_char)], dim=-1)
        c_emb = torch.cat([self.word_emb(c_ids), self.char_cnn(c_char)], dim=-1)
        q = self.dropout(torch.tanh(self.q_proj(q_emb)))      # (b, nq, 2h)
        c = self.dropout(torch.tanh(self.c_proj(c_emb)))      # (b, nc, 2h)

        # 双向注意力
        g = self.bi_attn(c, q, c_mask, q_mask)
        g = self.dropout(torch.tanh(self.proj_after_attn(g)))

        # 自注意力（跨句）
        s = self.self_attn(g, c_mask)
        s = self.dropout(torch.tanh(self.proj_after_self(s)))

        # 循环编码
        h_c, _ = self.context_gru(s)
        h_c = self.dropout(h_c)
        h_q, _ = self.q_gru(q)
        q_rep = torch.max(h_q, dim=1).values                  # (b, 2h)

        # span 起止
        start_logits = self.span_start(h_c).squeeze(-1)
        end_logits = self.span_end(h_c).squeeze(-1)
        start_logits = start_logits.masked_fill(c_mask == 0, -1e7)
        end_logits = end_logits.masked_fill(c_mask == 0, -1e7)

        # 三分类（span / yes / no）
        type_logits = self.ans_type(q_rep)

        # 支持事实：按句子聚合（取每句首末 token 的 h_c）
        b, nc, _ = h_c.size()
        max_sent = int(sent_ids.max().item()) + 1
        idx = torch.arange(nc, device=h_c.device).view(1, 1, nc).expand(b, max_sent, nc)
        # 构造 (b, max_sent, nc) 掩码：某 token 属于某句则为 1
        sent_onehot = torch.zeros(b, max_sent, nc, device=h_c.device)
        sent_onehot.scatter_(1, sent_ids.unsqueeze(1), 1.0)
        big = torch.full((b, max_sent, nc), nc, device=h_c.device, dtype=torch.long)
        pos = torch.where(sent_onehot > 0, idx, big)
        first_pos = pos.min(dim=2).values.clamp(max=nc - 1)   # (b, max_sent)
        last_pos = pos.max(dim=2).values.clamp(min=0, max=nc - 1)
        first_h = torch.gather(h_c, 1, first_pos.unsqueeze(-1).expand(-1, -1, 2 * self.hidden_size))
        last_h = torch.gather(h_c, 1, last_pos.unsqueeze(-1).expand(-1, -1, 2 * self.hidden_size))
        sent_rep = torch.cat([first_h, last_h], dim=-1)       # (b, nsent, 4h)
        sp_logits = self.sp_head(sent_rep)                    # (b, nsent, 2)

        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "type_logits": type_logits,
            "sp_logits": sp_logits,
        }


def compute_loss(outputs, batch, sp_lambda=1.0):
    """多任务损失：答案 span + 类型 + 支持事实。

    yes/no 样本的 span 位置为 -1，不参与 span 损失，只参与类型损失。
    """
    ce = nn.CrossEntropyLoss()
    span_mask = batch["ans_type"] == 0                       # 仅 span 类样本
    if span_mask.any():
        span_loss = ce(outputs["start_logits"][span_mask], batch["ans_start"][span_mask]) + \
                    ce(outputs["end_logits"][span_mask], batch["ans_end"][span_mask])
    else:
        span_loss = torch.tensor(0.0, device=outputs["start_logits"].device)
    type_loss = ce(outputs["type_logits"], batch["ans_type"])
    sp_logits = outputs["sp_logits"]
    sp_labels = batch["sp_labels"].long()
    sp_mask = batch["sp_mask"]
    # 只在有效句子位置计算支持事实损失
    sp_flat = sp_logits.view(-1, 2)
    labels_flat = sp_labels.view(-1)
    mask_flat = sp_mask.view(-1) == 1
    valid_logits = sp_flat[mask_flat]
    valid_labels = labels_flat[mask_flat]
    if valid_labels.numel() > 0:
        sp_loss = F.cross_entropy(valid_logits, valid_labels)
    else:
        sp_loss = torch.tensor(0.0, device=sp_logits.device)
    return span_loss + type_loss + sp_lambda * sp_loss
