"""
BERT + RRN 混合模型 — Chinese WSD

架构：
  [CLS] sentence [SEP] target_word : gloss [SEP]
    ↓
  BERT-base-chinese → hidden_states [batch, seq_len, 768]
    ↓
  RRN bounce mechanism:
    - 将 BERT hidden 投影到 state_dim (K, V)
    - 反弹 T 次：轻量注意力 + sin/cos 谐振更新
    - 加权聚合所有反弹输出
    ↓
  Linear → logit [batch, 1]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertConfig


class BERTRRN(nn.Module):
    """BERT 编码器 + RRN 谐振分类器"""

    def __init__(self, bert_model_name='google-bert/bert-base-chinese',
                 state_dim=256, num_bounces=16, dropout=0.3):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        # BERT 编码器（冻结前几层，仅微调后几层以加速训练）
        self.bert = BertModel.from_pretrained(bert_model_name)
        bert_hidden = self.bert.config.hidden_size  # 768

        # BERT hidden → RRN state 投影
        self.W_k = nn.Linear(bert_hidden, state_dim, bias=False)
        self.W_v = nn.Linear(bert_hidden, state_dim, bias=False)

        # RRN 可学习频率向量
        self.omega = nn.Parameter(torch.randn(state_dim) * 0.05)

        # RRN 轻量 MLP
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)

        # 每次反弹的输出 + 加权聚合
        self.readout = nn.Linear(state_dim, 1)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, input_ids, attention_mask, token_type_ids):
        """
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            token_type_ids: [batch, seq_len]
        Returns:
            logits: [batch, 1]
        """
        # BERT 编码
        bert_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        hidden_states = bert_out.last_hidden_state  # [batch, seq_len, 768]

        # RRN 处理 BERT hidden states
        batch_size = hidden_states.size(0)
        K = self.W_k(hidden_states)  # [batch, seq_len, state_dim]
        V = self.W_v(hidden_states)

        h = torch.zeros(batch_size, self.state_dim, device=hidden_states.device)

        bounce_outputs = []
        for t in range(1, self.num_bounces + 1):
            # 轻量注意力：状态对 BERT token 表示做 attention
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            # Mask padding positions
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e9)
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)

            # 谐振更新
            omega_clamped = torch.tanh(self.omega) * math.pi
            cos_term = torch.cos(omega_clamped * t)
            sin_term = torch.sin(omega_clamped * t)
            h_new = h * cos_term + context * sin_term

            # 残差 + MLP + LayerNorm
            h_new = self.norm(h_new + self.mlp(h_new))
            h = h_new

            bounce_outputs.append(self.readout(h))

        # 加权聚合所有反弹输出
        weights = F.softmax(self.bounce_weights, dim=0)
        outputs_stack = torch.stack(bounce_outputs, dim=1)  # [batch, T, 1]
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output

    def freeze_bert_layers(self, num_freeze=6):
        """冻结 BERT 前 num_freeze 层以加速训练"""
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < num_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

    def unfreeze_bert(self):
        """解冻所有 BERT 参数"""
        for param in self.bert.parameters():
            param.requires_grad = True


class BERTRRNNoResonance(nn.Module):
    """消融版：BERT 编码器 + 无谐振 RRN"""

    def __init__(self, bert_model_name='google-bert/bert-base-chinese',
                 state_dim=256, num_bounces=16, dropout=0.3):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        self.bert = BertModel.from_pretrained(bert_model_name)
        bert_hidden = self.bert.config.hidden_size

        self.W_k = nn.Linear(bert_hidden, state_dim, bias=False)
        self.W_v = nn.Linear(bert_hidden, state_dim, bias=False)

        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)
        self.readout = nn.Linear(state_dim, 1)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, input_ids, attention_mask, token_type_ids):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids)
        hidden_states = bert_out.last_hidden_state

        batch_size = hidden_states.size(0)
        K = self.W_k(hidden_states)
        V = self.W_v(hidden_states)
        h = torch.zeros(batch_size, self.state_dim, device=hidden_states.device)

        bounce_outputs = []
        for _ in range(self.num_bounces):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e9)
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


# =========================================================================
# 缓存版本：跳过 BERT，直接消费预计算的 hidden states
# =========================================================================

class CachedRRN(nn.Module):
    """RRN 谐振分类器 — 输入为预计算的 BERT hidden states，无需 BERT forward"""

    def __init__(self, bert_hidden=768, state_dim=256, num_bounces=16, dropout=0.3):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        self.W_k = nn.Linear(bert_hidden, state_dim, bias=False)
        self.W_v = nn.Linear(bert_hidden, state_dim, bias=False)
        self.omega = nn.Parameter(torch.randn(state_dim) * 0.05)

        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)
        self.readout = nn.Linear(state_dim, 1)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, hidden_states, attention_mask):
        """
        Args:
            hidden_states: [batch, seq_len, bert_hidden] fp16 or fp32
            attention_mask: [batch, seq_len] bool
        Returns:
            logits: [batch, 1]
        """
        hidden_states = hidden_states.float()  # fp16 → fp32
        batch_size = hidden_states.size(0)
        K = self.W_k(hidden_states)
        V = self.W_v(hidden_states)
        h = torch.zeros(batch_size, self.state_dim, device=hidden_states.device)

        bounce_outputs = []
        for t in range(1, self.num_bounces + 1):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_scores = attn_scores.masked_fill(~attention_mask, -1e9)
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
        outputs_stack = torch.stack(bounce_outputs, dim=1)
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output


class CachedRRNNoResonance(nn.Module):
    """消融版 — 预计算 hidden states + 无谐振 RRN"""

    def __init__(self, bert_hidden=768, state_dim=256, num_bounces=16, dropout=0.3):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        self.W_k = nn.Linear(bert_hidden, state_dim, bias=False)
        self.W_v = nn.Linear(bert_hidden, state_dim, bias=False)

        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)
        self.readout = nn.Linear(state_dim, 1)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, hidden_states, attention_mask):
        hidden_states = hidden_states.float()
        batch_size = hidden_states.size(0)
        K = self.W_k(hidden_states)
        V = self.W_v(hidden_states)
        h = torch.zeros(batch_size, self.state_dim, device=hidden_states.device)

        bounce_outputs = []
        for _ in range(self.num_bounces):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_scores = attn_scores.masked_fill(~attention_mask, -1e9)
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
