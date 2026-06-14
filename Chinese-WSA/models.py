"""
Chinese WSD RRN 模型 — GlossBERT-style 句子-释义对二分类

输入：句子（目标词用 $...$ 标记）+ 释义
输出：二分类 (0=不匹配, 1=匹配)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RRN(nn.Module):
    """递归谐振网络 — 序列编码 + 二分类"""

    def __init__(self, vocab_size, embed_dim, state_dim, num_bounces, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        self.W_k = nn.Linear(embed_dim, state_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, state_dim, bias=False)
        self.omega = nn.Parameter(torch.randn(state_dim) * 0.05)

        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)
        self.readout = nn.Linear(state_dim, 1)  # 二分类输出
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len] token IDs
        Returns:
            logits: [batch, 1]
        """
        batch_size = x.size(0)
        x_emb = self.embedding(x)          # [batch, seq_len, embed_dim]
        x_emb = self.dropout(x_emb)

        K = self.W_k(x_emb)                 # [batch, seq_len, state_dim]
        V = self.W_v(x_emb)

        h = torch.zeros(batch_size, self.state_dim, device=x.device)

        bounce_outputs = []
        for t in range(1, self.num_bounces + 1):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)

            omega_clamped = torch.tanh(self.omega) * math.pi
            cos_term = torch.cos(omega_clamped * t)
            sin_term = torch.sin(omega_clamped * t)
            h_new = h * cos_term + context * sin_term

            h_new = self.norm(h_new + self.mlp(h_new))
            h = h_new
            bounce_outputs.append(self.readout(h))

        weights = F.softmax(self.bounce_weights, dim=0)
        outputs_stack = torch.stack(bounce_outputs, dim=1)  # [batch, T, 1]
        output = torch.einsum('bto,t->bo', outputs_stack, weights)  # [batch, 1]
        return output


class RRNNoResonance(nn.Module):
    """RRN 消融版 — 去掉谐振机制"""

    def __init__(self, vocab_size, embed_dim, state_dim, num_bounces, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        self.W_k = nn.Linear(embed_dim, state_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, state_dim, bias=False)

        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)
        self.readout = nn.Linear(state_dim, 1)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, x):
        batch_size = x.size(0)
        x_emb = self.embedding(x)
        x_emb = self.dropout(x_emb)

        K = self.W_k(x_emb)
        V = self.W_v(x_emb)
        h = torch.zeros(batch_size, self.state_dim, device=x.device)

        bounce_outputs = []
        for _ in range(self.num_bounces):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)

            h_new = h + context
            h_new = self.norm(h_new + self.mlp(h_new))
            h = h_new
            bounce_outputs.append(self.readout(h))

        weights = F.softmax(self.bounce_weights, dim=0)
        outputs_stack = torch.stack(bounce_outputs, dim=1)
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output
