"""
IMDB 实验模型

与 toys/models.py 结构一致，但针对 IMDB 分类任务做了适配。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RRN(nn.Module):
    """递归谐振网络"""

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
    """RRN 消融版本：去掉谐振，用普通加法替代"""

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


class RRNMultiBand(nn.Module):
    """多频带递归谐振网络 (Multi-Band RRN) — IMDB 版本（向量化）"""

    def __init__(self, input_dim, state_dim, num_bounces, output_dim,
                 num_bands=4, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.num_bands = num_bands
        self.hidden_dim = state_dim
        assert state_dim % num_bands == 0
        self.band_dim = state_dim // num_bands

        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)
        self.base_omega = nn.Parameter(torch.randn(num_bands) * 0.1)

        self.band_mlp = nn.Sequential(
            nn.Linear(self.band_dim, self.band_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.band_dim * 2, self.band_dim),
        )
        self.band_norm = nn.LayerNorm(self.band_dim)

        self.freq_adapt = nn.Sequential(
            nn.Linear(state_dim, state_dim // 4),
            nn.Tanh(),
            nn.Linear(state_dim // 4, num_bands),
        )

        self.readout = nn.Linear(state_dim, output_dim)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('geom_mult', 2.0 ** torch.arange(num_bands, dtype=torch.float32))

    def forward(self, x):
        B = x.size(0)
        KV = self.W_k(x)
        VV = self.W_v(x)
        h = torch.zeros(B, self.state_dim, device=x.device)

        bounce_outputs = []
        for bounce_t in range(1, self.num_bounces + 1):
            scale = self.state_dim ** 0.5
            attn_scores = torch.bmm(KV, h.unsqueeze(-1)).squeeze(-1) / scale
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), VV).squeeze(1)

            h_bands = h.view(B, self.num_bands, self.band_dim)
            ctx_bands = context.view(B, self.num_bands, self.band_dim)

            omega_k = self.base_omega * self.geom_mult
            cos_t = torch.cos(omega_k * bounce_t)
            sin_t = torch.sin(omega_k * bounce_t)
            h_res = h_bands * cos_t.view(1, -1, 1) + ctx_bands * sin_t.view(1, -1, 1)

            h_flat = h_res.view(B * self.num_bands, self.band_dim)
            h_flat = self.band_norm(h_flat + self.band_mlp(h_flat))
            h_new = h_flat.view(B, self.state_dim)

            freq_delta = 0.05 * self.freq_adapt(h_new)
            self.base_omega.data += freq_delta.mean(dim=0)
            h = h_new
            bounce_outputs.append(self.readout(self.dropout(h)))

        weights = F.softmax(self.bounce_weights, dim=0)
        outputs_stack = torch.stack(bounce_outputs, dim=1)
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output


class RRNMultiBandNoRes(nn.Module):
    """多频带 RRN 消融版（无谐振）— IMDB 版本（向量化）"""

    def __init__(self, input_dim, state_dim, num_bounces, output_dim,
                 num_bands=4, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.num_bands = num_bands
        self.hidden_dim = state_dim
        assert state_dim % num_bands == 0
        self.band_dim = state_dim // num_bands

        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)
        self.alpha = nn.Parameter(torch.ones(num_bands))
        self.beta = nn.Parameter(torch.ones(num_bands))

        self.band_mlp = nn.Sequential(
            nn.Linear(self.band_dim, self.band_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.band_dim * 2, self.band_dim),
        )
        self.band_norm = nn.LayerNorm(self.band_dim)

        self.readout = nn.Linear(state_dim, output_dim)
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B = x.size(0)
        KV = self.W_k(x)
        VV = self.W_v(x)
        h = torch.zeros(B, self.state_dim, device=x.device)

        bounce_outputs = []
        for _ in range(self.num_bounces):
            scale = self.state_dim ** 0.5
            attn_scores = torch.bmm(KV, h.unsqueeze(-1)).squeeze(-1) / scale
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), VV).squeeze(1)

            h_bands = h.view(B, self.num_bands, self.band_dim)
            ctx_bands = context.view(B, self.num_bands, self.band_dim)

            h_res = (self.alpha.view(1, -1, 1) * h_bands +
                     self.beta.view(1, -1, 1) * ctx_bands)

            h_flat = h_res.view(B * self.num_bands, self.band_dim)
            h_flat = self.band_norm(h_flat + self.band_mlp(h_flat))
            h = h_flat.view(B, self.state_dim)
            bounce_outputs.append(self.readout(self.dropout(h)))

        weights = F.softmax(self.bounce_weights, dim=0)
        outputs_stack = torch.stack(bounce_outputs, dim=1)
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output


# ===========================================================================
# Mamba S6 — 纯 PyTorch 精简实现
# ===========================================================================

class MambaBlock(nn.Module):
    """单个 Mamba S6 块 — 选择性状态空间模型"""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank=None, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        d_inner = int(d_model * expand)
        self.dt_rank = dt_rank or max(d_model // 16, 1)

        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=False,
        )
        self.x_proj = nn.Linear(d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)
        self.A_log = nn.Parameter(torch.randn(d_inner, d_state) * 0.01)
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        B, L, D = x.shape

        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)

        u = u.transpose(1, 2)
        u = self.conv1d(u)[:, :, :L]
        u = u.transpose(1, 2)
        u = F.silu(u)

        params = self.x_proj(u)
        dt_in = params[..., :self.dt_rank]
        B_ssm = params[..., self.dt_rank:self.dt_rank + self.d_state]
        C_ssm = params[..., self.dt_rank + self.d_state:]

        delta = self.dt_proj(dt_in)
        y_ssm = self._selective_scan(u, delta, B_ssm, C_ssm)
        y_ssm = y_ssm + u * self.D

        y = y_ssm * F.silu(z)
        y = self.out_proj(y)
        y = self.dropout(y)
        return self.norm(residual + y)

    def _selective_scan(self, u, delta, B_ssm, C_ssm):
        batch, L, D_inner = u.shape
        device, dtype = u.device, u.dtype

        delta = F.softplus(delta)
        delta_A = torch.exp(delta.unsqueeze(-1) * self.A_log)
        delta_B_u = delta.unsqueeze(-1) * B_ssm.unsqueeze(2) * u.unsqueeze(-1)

        h = torch.zeros(batch, D_inner, self.d_state, device=device, dtype=dtype)
        ys = []
        for i in range(L):
            h = delta_A[:, i] * h + delta_B_u[:, i]
            y_i = torch.einsum('bdn,bn->bd', h, C_ssm[:, i])
            ys.append(y_i)
        return torch.stack(ys, dim=1)


class FastMamba(nn.Module):
    """纯 PyTorch Mamba 序列编码器 — IMDB 分类用"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1,
                 d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([
            MambaBlock(hidden_dim, d_state, d_conv, expand,
                       dropout=dropout if i < num_layers - 1 else 0.0)
            for i in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_out(x)
        h = x.mean(dim=1)
        h = self.dropout(h)
        return self.output_proj(h)


# ===========================================================================
# RWKV-4 — 简化实现（纯 PyTorch，从零训练）
# ===========================================================================

class RWKV4Block(nn.Module):
    """简化版 RWKV-4 块：time-mixing (WKV) + channel-mixing (FFN)"""

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        # -- Time-mixing (WKV attention) --
        self.ln1 = nn.LayerNorm(d_model)
        self.time_maa = nn.Parameter(torch.ones(d_model))
        self.time_decay = nn.Parameter(torch.zeros(d_model))
        self.time_first = nn.Parameter(torch.zeros(d_model))
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.time_out = nn.Linear(d_model, d_model, bias=False)

        # -- Channel-mixing (FFN) --
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn_maa = nn.Parameter(torch.ones(d_model))
        self.ffn_key = nn.Linear(d_model, d_model, bias=False)
        self.ffn_value = nn.Linear(d_model, d_model, bias=False)
        self.ffn_receptance = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _time_shift(self, x, maa):
        B, L, D = x.shape
        shifted = torch.empty_like(x)
        shifted[:, 0] = x[:, 0]
        shifted[:, 1:] = (1 - maa) * x[:, 1:] + maa * x[:, :-1]
        return shifted

    def forward(self, x):
        B, L, D = x.shape

        # ---- Time mixing (WKV attention) ----
        xx = self.ln1(x)
        xx_s = self._time_shift(xx, self.time_maa)

        r = torch.sigmoid(self.receptance(xx_s))
        k = self.key(xx_s)
        v = self.value(xx_s)

        w = torch.exp(-torch.exp(self.time_decay))
        u = self.time_first

        state = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        wkv_outs = []
        for t in range(L):
            state = w * state + k[:, t] * v[:, t]
            y_t = state + u * k[:, t] * v[:, t]
            wkv_outs.append(r[:, t] * y_t)

        dx = self.time_out(torch.stack(wkv_outs, dim=1))
        x = x + self.dropout(dx)

        # ---- Channel mixing (FFN) ----
        xx = self.ln2(x)
        xx_s = self._time_shift(xx, self.ffn_maa)

        k_ffn = torch.relu(self.ffn_key(xx_s)).pow(2)
        r_ffn = torch.sigmoid(self.ffn_receptance(xx_s))
        v_ffn = self.ffn_value(k_ffn)

        x = x + self.dropout(r_ffn * v_ffn)
        return x


class FastRWKV4(nn.Module):
    """RWKV-4 序列编码器，用于 IMDB 分类"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1,
                 dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.input_proj = (nn.Linear(input_dim, hidden_dim)
                           if input_dim != hidden_dim else nn.Identity())

        self.blocks = nn.ModuleList([
            RWKV4Block(hidden_dim,
                       dropout=dropout if i < num_layers - 1 else 0.0)
            for i in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm_out(x)
        h = x.mean(dim=1)
        h = self.dropout(h)
        return self.output_proj(h)


# ---------------------------------------------------------------------------
# IMDB 分类器包装
# ---------------------------------------------------------------------------

class IMDBClassifier(nn.Module):
    def __init__(self, encoder, vocab_size, embed_dim, num_classes=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.encoder = encoder
        self.classifier = nn.Linear(encoder.hidden_dim, num_classes)

    def forward(self, x):
        # x: [batch, seq_len] token IDs
        mask = (x != 0).float().unsqueeze(-1)  # [batch, seq_len, 1]
        x_emb = self.embedding(x) * mask       # padding 位置清零
        logits = self.encoder(x_emb)           # [batch, num_classes]
        return logits


def build_encoder(model_name, embed_dim, state_dim, num_bounces, num_layers, dropout):
    output_dim = 2  # 二分类
    if model_name == 'rrn':
        return RRN(embed_dim, state_dim, num_bounces, output_dim, dropout)
    elif model_name == 'rrn_no_res':
        return RRNNoResonance(embed_dim, state_dim, num_bounces, output_dim, dropout)
    elif model_name == 'rrn_multiband':
        return RRNMultiBand(embed_dim, state_dim, num_bounces, output_dim,
                            num_bands=4, dropout=dropout)
    elif model_name == 'rrn_multiband_nores':
        return RRNMultiBandNoRes(embed_dim, state_dim, num_bounces, output_dim,
                                 num_bands=4, dropout=dropout)
    elif model_name == 'rnn':
        return SimpleRNN(embed_dim, state_dim, output_dim, num_layers, dropout)
    elif model_name == 'mamba':
        return FastMamba(embed_dim, state_dim, output_dim,
                         num_layers=num_layers, dropout=dropout)
    elif model_name == 'rwkv4':
        return FastRWKV4(embed_dim, state_dim, output_dim,
                         num_layers=num_layers, dropout=dropout)
    else:
        return SimpleLSTM(embed_dim, state_dim, output_dim, num_layers, dropout)
