"""
DNALongBench 模型：DNA 序列分类（二分类）
"""

import math
import torch
import torch.nn as nn


class RRN(nn.Module):
    """递归谐振网络"""
    def __init__(self, input_dim, state_dim, num_bounces, output_dim, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.output_dim = output_dim
        self.hidden_dim = output_dim

        self.query_proj = nn.Linear(state_dim, state_dim)
        self.key_proj = nn.Linear(input_dim, state_dim)
        self.value_proj = nn.Linear(input_dim, state_dim)
        self.scale = math.sqrt(state_dim)

        self.freq = nn.Parameter(torch.randn(state_dim) * 0.01)
        self.update_gate = nn.Linear(state_dim * 2, state_dim)
        self.output_proj = nn.Linear(state_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(state_dim)

    def forward(self, x):
        B, L, _ = x.shape
        h = torch.zeros(B, self.state_dim, device=x.device, dtype=x.dtype)
        outputs = []

        for t in range(self.num_bounces):
            q = self.query_proj(h).unsqueeze(1)
            k = self.key_proj(x)
            v = self.value_proj(x)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
            attn_weights = torch.softmax(attn_scores, dim=-1)
            context = torch.matmul(attn_weights, v).squeeze(1)

            freq_t = self.freq * (t + 1)
            cos_t = torch.cos(freq_t)
            sin_t = torch.sin(freq_t)
            h_osc = h * cos_t + context * sin_t

            gate = torch.sigmoid(self.update_gate(torch.cat([h, context], dim=-1)))
            h = gate * h_osc + (1 - gate) * h
            h = self.layer_norm(h)
            outputs.append(h)

        last_bounce_out = self.output_proj(self.dropout(outputs[-1])).unsqueeze(1).expand(-1, L, -1)
        return last_bounce_out, h, torch.stack(outputs, dim=1)


class RRNNoResonance(nn.Module):
    """RRN 消融：去掉谐振，用普通加法"""
    def __init__(self, input_dim, state_dim, num_bounces, output_dim, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.output_dim = output_dim
        self.hidden_dim = output_dim

        self.query_proj = nn.Linear(state_dim, state_dim)
        self.key_proj = nn.Linear(input_dim, state_dim)
        self.value_proj = nn.Linear(input_dim, state_dim)
        self.scale = math.sqrt(state_dim)

        self.update_gate = nn.Linear(state_dim * 2, state_dim)
        self.output_proj = nn.Linear(state_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(state_dim)

    def forward(self, x):
        B, L, _ = x.shape
        h = torch.zeros(B, self.state_dim, device=x.device, dtype=x.dtype)
        outputs = []

        for t in range(self.num_bounces):
            q = self.query_proj(h).unsqueeze(1)
            k = self.key_proj(x)
            v = self.value_proj(x)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
            attn_weights = torch.softmax(attn_scores, dim=-1)
            context = torch.matmul(attn_weights, v).squeeze(1)

            h = h + context
            gate = torch.sigmoid(self.update_gate(torch.cat([h, context], dim=-1)))
            h = gate * h + (1 - gate) * h
            h = self.layer_norm(h)
            outputs.append(h)

        last_bounce_out = self.output_proj(self.dropout(outputs[-1])).unsqueeze(1).expand(-1, L, -1)
        return last_bounce_out, h, torch.stack(outputs, dim=1)


class SimpleRNN(nn.Module):
    """标准 RNN"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.output_proj(self.dropout(out))
        return out, None, None


class SimpleLSTM(nn.Module):
    """标准 LSTM"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.output_proj(self.dropout(out))
        return out, None, None


class TransformerEncoder(nn.Module):
    """简单 Transformer Encoder"""
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, output_dim, dropout=0.1, max_len=8192):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_emb = nn.Embedding(max_len, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, _ = x.shape
        x = self.input_proj(x)
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_emb(pos)
        out = self.transformer(x)
        out = self.output_proj(self.dropout(out))
        return out, None, None


class DNAClassifier(nn.Module):
    """DNA 序列分类器：Embedding (or one-hot) + Encoder + 二分类头"""
    def __init__(self, encoder, vocab_size=5, embed_dim=64, dropout=0.1, use_embedding=True):
        super().__init__()
        self.use_embedding = use_embedding
        if use_embedding:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=4)
            self.input_proj = None
        else:
            self.embedding = None
            # one-hot is [B, L, 4], need proj to embed_dim
            self.input_proj = nn.Linear(4, embed_dim)
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(encoder.hidden_dim, 1)

    def forward(self, x):
        if self.use_embedding:
            embedded = self.embedding(x)
        else:
            embedded = self.input_proj(x)
        out, _, _ = self.encoder(embedded)
        out = out.mean(dim=1)
        out = self.fc(self.dropout(out))
        return out.squeeze(-1)


def build_encoder(model_name, embed_dim, state_dim, num_bounces, num_layers, dropout):
    if model_name == "rrn":
        return RRN(embed_dim, state_dim, num_bounces, state_dim, dropout)
    elif model_name == "rrn_nores":
        return RRNNoResonance(embed_dim, state_dim, num_bounces, state_dim, dropout)
    elif model_name == "rnn":
        return SimpleRNN(embed_dim, state_dim, state_dim, num_layers, dropout)
    elif model_name == "lstm":
        return SimpleLSTM(embed_dim, state_dim, state_dim, num_layers, dropout)
    elif model_name == "transformer":
        return TransformerEncoder(embed_dim, state_dim, num_layers, num_heads=4,
                                   output_dim=state_dim, dropout=dropout, max_len=8192)
    else:
        raise ValueError(f"Unknown model: {model_name}")
