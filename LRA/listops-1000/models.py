"""
LRA ListOps-1000 模型

对比模型：
- RRN：递归谐振网络
- RRN-noRes：消融版
- RNN / LSTM：标准循环网络
- Transformer：简化版（作为 attention 基线）
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================================================================
# 序列编码器（复用核心逻辑）
# ========================================================================

class RRN(nn.Module):
    def __init__(self, input_dim, state_dim, num_bounces, output_dim, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)
        self.omega = nn.Parameter(torch.randn(state_dim) * 0.05)

        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)
        self.readout = nn.Linear(state_dim, output_dim)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, x):
        batch_size = x.size(0)
        K = self.W_k(x)
        V = self.W_v(x)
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
        outputs_stack = torch.stack(bounce_outputs, dim=1)
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output


class RRNNoResonance(nn.Module):
    def __init__(self, input_dim, state_dim, num_bounces, output_dim, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim

        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)

        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)
        self.readout = nn.Linear(state_dim, output_dim)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, x):
        batch_size = x.size(0)
        K = self.W_k(x)
        V = self.W_v(x)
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


class SimpleRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rnn = nn.RNN(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.rnn.num_layers, x.size(0), self.rnn.hidden_size, device=x.device)
        out, _ = self.rnn(x, h0)
        return self.output_proj(out[:, -1, :])


class SimpleLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, device=x.device)
        c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.output_proj(out[:, -1, :])


class SimpleTransformer(nn.Module):
    """简化版 Transformer Encoder（序列分类）"""

    def __init__(self, input_dim, embed_dim, num_heads, num_layers,
                 output_dim, dropout=0.1, max_len=2000):
        super().__init__()
        self.embed_dim = embed_dim

        # 输入投影
        self.input_proj = nn.Linear(input_dim, embed_dim)

        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout, activation='gelu',
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # 分类头（用 mean pooling + linear）
        self.head = nn.Linear(embed_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, seq_len, input_dim]
        x = self.input_proj(x)  # [batch, seq_len, embed_dim]
        seq_len = x.size(1)
        x = x + self.pos_embed[:, :seq_len, :]
        x = self.dropout(x)

        x = self.transformer(x)  # [batch, seq_len, embed_dim]
        x = self.norm(x)

        # Mean pooling over sequence
        x = x.mean(dim=1)  # [batch, embed_dim]
        return self.head(x)


# ========================================================================
# 分类器包装
# ========================================================================

class ListOpsClassifier(nn.Module):
    def __init__(self, encoder, vocab_size, embed_dim, num_classes=10, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.encoder = encoder

    def forward(self, x):
        # x: [batch, seq_len]
        mask = (x != 0).float().unsqueeze(-1)
        x_emb = self.embedding(x) * mask
        return self.encoder(x_emb)


def build_encoder(model_name, embed_dim, state_dim, num_bounces, num_layers,
                  num_heads, dropout, max_len=2000):
    output_dim = 10  # 0-9
    if model_name == 'rrn':
        return RRN(embed_dim, state_dim, num_bounces, output_dim, dropout)
    elif model_name == 'rrn_no_res':
        return RRNNoResonance(embed_dim, state_dim, num_bounces, output_dim, dropout)
    elif model_name == 'rnn':
        return SimpleRNN(embed_dim, state_dim, output_dim, num_layers, dropout)
    elif model_name == 'lstm':
        return SimpleLSTM(embed_dim, state_dim, output_dim, num_layers, dropout)
    elif model_name == 'transformer':
        return SimpleTransformer(embed_dim, state_dim, num_heads, num_layers,
                                 output_dim, dropout, max_len)
    else:
        raise ValueError(f"Unknown model: {model_name}")
