"""
RRN + BiRNN 混合架构 — MLM 预训练

  masked_sequence → RRN bounce × T → h_T（全局语义）
                                    ↓
                  → h_T 初始化 BiGRU → fwd_h[j], bwd_h[j]（逐位置上下文）
                                    ↓
                per_pos[j] = [fwd_h[j]; bwd_h[j]; h_T; x_emb[j]]
                                    ↓
                            MLP → vocab logits

RRN 擅长全局压缩，BiRNN 擅长逐位置上下文感知，互补。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLMRRN(nn.Module):
    """RRN 全局编码 + BiGRU 逐位置解码"""

    def __init__(self, vocab_size, embed_dim=256, state_dim=256, rnn_dim=256,
                 num_bounces=12, num_rnn_layers=2, dropout=0.1, max_len=256):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.vocab_size = vocab_size

        # Embeddings
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm_input = nn.LayerNorm(embed_dim)

        # ---- RRN 全局编码器 ----
        self.W_k = nn.Linear(embed_dim, state_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, state_dim, bias=False)
        self.omega = nn.Parameter(torch.randn(state_dim) * 0.05)

        self.rrn_mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.rrn_norm = nn.LayerNorm(state_dim)

        # RRN 全局状态 → GRU 初始化
        self.state_to_gru_h0 = nn.Linear(state_dim, num_rnn_layers * 2 * rnn_dim, bias=False)

        # ---- BiGRU 逐位置编码器 ----
        self.bigru = nn.GRU(
            input_size=embed_dim, hidden_size=rnn_dim,
            num_layers=num_rnn_layers, batch_first=True,
            bidirectional=True, dropout=dropout if num_rnn_layers > 1 else 0,
        )

        # ---- 逐位置输出头 ----
        # 输入: gru_out (2*rnn_dim) + global_h (state_dim) + x_emb (embed_dim)
        fusion_dim = 2 * rnn_dim + state_dim + embed_dim
        self.output_mlp = nn.Sequential(
            nn.Linear(fusion_dim, state_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim, embed_dim),
        )
        self.output_norm = nn.LayerNorm(embed_dim)
        self.output_head = nn.Linear(embed_dim, vocab_size, bias=True)

    def forward(self, input_ids):
        """
        Args:
            input_ids: [batch, seq_len]
        Returns:
            logits: [batch, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # ---- Embeddings ----
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        x_emb = self.embedding(input_ids) + self.pos_embedding(positions)
        x_emb = self.dropout(self.norm_input(x_emb))

        # ---- RRN 全局编码 ----
        K = self.W_k(x_emb)
        V = self.W_v(x_emb)
        pad_mask = (input_ids != 0).float()

        h = torch.zeros(batch_size, self.state_dim, device=device)
        for t in range(1, self.num_bounces + 1):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_scores = attn_scores.masked_fill(pad_mask == 0, -1e9)
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)

            omega_c = torch.tanh(self.omega) * math.pi
            h_new = h * torch.cos(omega_c * t) + context * torch.sin(omega_c * t)
            h_new = self.rrn_norm(h_new + self.rrn_mlp(h_new))
            h = h_new

        # ---- RRN → GRU 初始化 ----
        num_rnn_layers = self.bigru.num_layers
        rnn_dim = self.bigru.hidden_size
        h0 = self.state_to_gru_h0(h)  # [B, num_layers * 2 * rnn_dim]
        h0 = h0.view(batch_size, num_rnn_layers * 2, rnn_dim)
        h0 = h0.permute(1, 0, 2).contiguous()  # [num_layers*2, B, rnn_dim]

        # ---- BiGRU 逐位置编码 ----
        gru_out, _ = self.bigru(x_emb, h0)  # [B, L, 2*rnn_dim]

        # ---- 逐位置输出 ----
        h_expanded = h.unsqueeze(1).expand(-1, seq_len, -1)
        per_pos = torch.cat([gru_out, h_expanded, x_emb], dim=-1)

        per_pos = self.output_mlp(per_pos)
        per_pos = self.output_norm(per_pos)
        logits = self.output_head(per_pos)

        return logits

    def get_pooled_output(self, input_ids):
        """提取全局语义向量 h_T，用于下游分类任务"""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        x_emb = self.embedding(input_ids) + self.pos_embedding(positions)
        x_emb = self.dropout(self.norm_input(x_emb))

        K = self.W_k(x_emb)
        V = self.W_v(x_emb)
        pad_mask = (input_ids != 0).float()

        h = torch.zeros(batch_size, self.state_dim, device=device)
        for t in range(1, self.num_bounces + 1):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_scores = attn_scores.masked_fill(pad_mask == 0, -1e9)
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)
            omega_c = torch.tanh(self.omega) * math.pi
            h_new = h * torch.cos(omega_c * t) + context * torch.sin(omega_c * t)
            h_new = self.rrn_norm(h_new + self.rrn_mlp(h_new))
            h = h_new

        return h  # [B, state_dim]
