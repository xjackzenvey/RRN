import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RRN(nn.Module):
    """递归谐振网络 (Recursive Resonance Network)

    核心思想：用一个状态向量在输入序列上反复"反弹"，
    每次通过轻量注意力提取上下文，再用 sin/cos 谐振更新状态。

    改进：按照 rrn.md 原始设计，收集每次反弹的输出并加权聚合。
    """

    def __init__(self, input_dim, state_dim, num_bounces, output_dim, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces

        # 输入投影（轻量注意力所需的 K, V）
        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)

        # 可学习频率向量（用小值初始化，避免 sin/cos 震荡过快）
        self.omega = nn.Parameter(torch.randn(state_dim) * 0.05)

        # 轻量 MLP + LayerNorm
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.norm = nn.LayerNorm(state_dim)

        # 每次反弹的读出投影
        self.readout = nn.Linear(state_dim, output_dim)

        # 反弹输出聚合权重
        self.bounce_weights = nn.Parameter(torch.ones(num_bounces))

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            output: [batch, output_dim]
        """
        batch_size = x.size(0)

        # 预计算 K, V
        K = self.W_k(x)  # [batch, seq_len, state_dim]
        V = self.W_v(x)  # [batch, seq_len, state_dim]

        # 初始状态
        h = torch.zeros(batch_size, self.state_dim, device=x.device)

        # 收集每次反弹的输出
        bounce_outputs = []

        # 递归谐振
        for t in range(1, self.num_bounces + 1):
            # 1. 轻量注意力：从输入中提取与当前状态最相关的上下文
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.state_dim)
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)

            # 2. 谐振更新（核心创新）
            # 对 omega 做 soft clamp，避免数值爆炸导致 sin/cos 剧烈震荡
            omega_clamped = torch.tanh(self.omega) * math.pi
            cos_term = torch.cos(omega_clamped * t)
            sin_term = torch.sin(omega_clamped * t)
            h_new = h * cos_term + context * sin_term

            # 3. 残差 + 轻量 MLP + LayerNorm
            h_new = self.norm(h_new + self.mlp(h_new))
            h = h_new

            # 4. 每次反弹都产生一个读出
            o_t = self.readout(h)
            bounce_outputs.append(o_t)

        # 5. 加权聚合所有反弹输出
        weights = F.softmax(self.bounce_weights, dim=0)  # [num_bounces]
        # bounce_outputs: list of [batch, output_dim]
        outputs_stack = torch.stack(bounce_outputs, dim=1)  # [batch, num_bounces, output_dim]
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output


class RRNNoResonance(nn.Module):
    """RRN 的消融版本：去掉谐振机制，用普通加法替代 sin/cos

    用于验证"谐振机制本身是否有效"。
    """

    def __init__(self, input_dim, state_dim, num_bounces, output_dim, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces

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

            # 普通加法替代谐振（与 rrn.md 原始描述一致）
            h_new = h + context

            h_new = self.norm(h_new + self.mlp(h_new))
            h = h_new

            bounce_outputs.append(self.readout(h))

        weights = F.softmax(self.bounce_weights, dim=0)
        outputs_stack = torch.stack(bounce_outputs, dim=1)
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output


class RRNGeoInit(nn.Module):
    """RRN with geometric frequency initialization.

    Identical to RRN in architecture, but omega is initialized with
    geometrically-spaced values to provide diverse frequency coverage
    from the start, rather than random small values near zero.

    omega[i] = base * 2^(i / step) * sign(randn) * pi
    """

    def __init__(self, input_dim, state_dim, num_bounces, output_dim,
                 geo_base=0.01, geo_step=None, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces

        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)

        # 几何级数初始化 omega
        step = geo_step or max(state_dim // 4, 1)
        raw = torch.tensor([geo_base * (2.0 ** (i / step))
                           for i in range(state_dim)], dtype=torch.float32)
        raw = raw * math.pi
        signs = torch.randint(0, 2, (state_dim,), dtype=torch.float32) * 2 - 1
        self.omega = nn.Parameter(raw * signs)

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


class SimpleRNN(nn.Module):
    """标准 RNN 基线"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.rnn = nn.RNN(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        out, _ = self.rnn(x, h0)
        h = out[:, -1, :]
        return self.output_proj(h)


class SimpleLSTM(nn.Module):
    """标准 LSTM 基线"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        h = out[:, -1, :]
        return self.output_proj(h)


# ===========================================================================
# Mamba S6 — 纯 PyTorch 精简实现（零外部依赖，可直接 torch.compile 加速）
# ===========================================================================

class RRNMultiBand(nn.Module):
    """多频带递归谐振网络 (Multi-Band RRN)

    将状态向量分割为 K 个独立频带，每个频带有自己的基频（几何级数间隔）。
    频带内独立谐振 + 独立 MLP，频带间不混合。

    向量化实现：所有频带在单个 batch 维度中并行处理，零 Python 循环开销。
    """

    def __init__(self, input_dim, state_dim, num_bounces, output_dim,
                 num_bands=4, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.num_bands = num_bands
        assert state_dim % num_bands == 0, \
            f"state_dim ({state_dim}) must be divisible by num_bands ({num_bands})"
        self.band_dim = state_dim // num_bands

        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)

        self.base_omega = nn.Parameter(torch.randn(num_bands) * 0.1)

        # 单个 MLP + LayerNorm，以向量化方式作用于所有频带
        # 输入：将 [B*K, band_dim] 重塑，MLP 看到的是扁平化的频带维度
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

        # 预计算几何级数乘数 [1, 2, 4, 8, ...]
        self.register_buffer('geom_mult', 2.0 ** torch.arange(num_bands, dtype=torch.float32))

    def forward(self, x):
        B = x.size(0)
        KV = self.W_k(x)                              # [B, L, state_dim]
        VV = self.W_v(x)
        h = torch.zeros(B, self.state_dim, device=x.device)

        bounce_outputs = []
        for bounce_t in range(1, self.num_bounces + 1):
            # 1. 共享注意力
            scale = self.state_dim ** 0.5
            attn_scores = torch.bmm(KV, h.unsqueeze(-1)).squeeze(-1) / scale
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), VV).squeeze(1)

            # 2. 重塑为 [B, K, Dk]
            h_bands = h.view(B, self.num_bands, self.band_dim)         # [B, K, Dk]
            ctx_bands = context.view(B, self.num_bands, self.band_dim)

            # 3. 向量化谐振：所有频带一次性计算
            omega_k = self.base_omega * self.geom_mult                # [K]
            cos_t = torch.cos(omega_k * bounce_t)                      # [K]
            sin_t = torch.sin(omega_k * bounce_t)                      # [K]
            # 广播: [B, K, Dk] * [1, K, 1] + [B, K, Dk] * [1, K, 1]
            h_res = h_bands * cos_t.view(1, -1, 1) + ctx_bands * sin_t.view(1, -1, 1)

            # 4. 向量化带内 MLP + Norm
            # [B, K, Dk] → [B*K, Dk] → MLP → [B*K, Dk] → [B, K, Dk]
            h_flat = h_res.view(B * self.num_bands, self.band_dim)
            h_flat = self.band_norm(h_flat + self.band_mlp(h_flat))
            h_new = h_flat.view(B, self.state_dim)

            # 5. 频率自适应
            freq_delta = 0.05 * self.freq_adapt(h_new)
            self.base_omega.data += freq_delta.mean(dim=0)

            h = h_new
            bounce_outputs.append(self.readout(self.dropout(h)))

        weights = F.softmax(self.bounce_weights, dim=0)
        outputs_stack = torch.stack(bounce_outputs, dim=1)
        output = torch.einsum('bto,t->bo', outputs_stack, weights)
        return output


class RRNMultiBandNoRes(nn.Module):
    """多频带 RRN 消融版本：去掉谐振机制

    与 RRNMultiBand 结构相同（K bands + 带内 MLP），
    将 sin/cos 谐振替换为可学习的标量混合：h_k = α_k * h_k + β_k * context_k
    """

    def __init__(self, input_dim, state_dim, num_bounces, output_dim,
                 num_bands=4, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.num_bands = num_bands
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

            # 向量化标量混合: [B, K, Dk] * [1, K, 1]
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


class MambaBlock(nn.Module):
    """单个 Mamba S6 块

    Mamba = Selective State Space Model (S6).
    核心创新：SSM 的参数 (Δ, B, C) 由输入决定，而非固定。

    与标准 Transformer 的区别：
    - Transformer: O(L²) 注意力
    - Mamba: O(L·D·N) 选择性扫描，线性复杂度
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank=None, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        d_inner = int(d_model * expand)
        self.dt_rank = dt_rank or max(d_model // 16, 1)

        # 输入投影 → x (SSM 输入) 和 z (门控)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)

        # 因果深度可分离卷积（局部时域平滑）
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=False,
        )

        # 选择参数投影：Δ_rank + B(state) + C(state)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + d_state * 2, bias=False)

        # Δ 升维：dt_rank → d_inner
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        # 状态矩阵 A（对角矩阵，每通道独立），log 空间保证稳定
        self.A_log = nn.Parameter(torch.randn(d_inner, d_state) * 0.01)

        # 直连跳接 D
        self.D = nn.Parameter(torch.ones(d_inner))

        # 输出投影
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [B, L, D]
        residual = x
        B, L, D = x.shape

        # ---- 1. 输入投影 ----
        xz = self.in_proj(x)                        # [B, L, 2*d_inner]
        u, z = xz.chunk(2, dim=-1)                  # each [B, L, d_inner]

        # ---- 2. 因果 1D 卷积 ----
        u = u.transpose(1, 2)                       # [B, d_inner, L]
        u = self.conv1d(u)[:, :, :L]                # causal: 截掉 padding 的 future
        u = u.transpose(1, 2)                       # [B, L, d_inner]
        u = F.silu(u)

        # ---- 3. 选择性 SSM 参数 ----
        params = self.x_proj(u)                     # [B, L, dt_rank + 2*d_state]
        dt_in = params[..., :self.dt_rank]           # [B, L, dt_rank]
        B_ssm = params[..., self.dt_rank:self.dt_rank + self.d_state]
        C_ssm = params[..., self.dt_rank + self.d_state:]

        delta = self.dt_proj(dt_in)                 # [B, L, d_inner]

        # ---- 4. 选择性扫描 ----
        y_ssm = self._selective_scan(u, delta, B_ssm, C_ssm)  # [B, L, d_inner]
        y_ssm = y_ssm + u * self.D                  # 直连跳接

        # ---- 5. 门控 + 输出 ----
        y = y_ssm * F.silu(z)                       # [B, L, d_inner]
        y = self.out_proj(y)                        # [B, L, D]
        y = self.dropout(y)

        return self.norm(residual + y)

    def _selective_scan(self, u, delta, B_ssm, C_ssm):
        """选择性 SSM 扫描（纯 Python 循环版本）

        SSM 递推: h_t = Ā_t·h_{t-1} + B̄_t·u_t
                  y_t = C_t·h_t

        其中 Ā_t = exp(Δ_t·A),  B̄_t = Δ_t·B_t
        """
        batch, L, D_inner = u.shape
        device, dtype = u.device, u.dtype

        # 离散化
        delta = F.softplus(delta)
        delta_A = torch.exp(delta.unsqueeze(-1) * self.A_log)  # [batch, L, D_inner, d_state]

        # B̄_u = Δ·B·u: [batch, L, D_inner, d_state]
        delta_B_u = delta.unsqueeze(-1) * B_ssm.unsqueeze(2) * u.unsqueeze(-1)

        # 逐位置扫描
        h = torch.zeros(batch, D_inner, self.d_state, device=device, dtype=dtype)
        ys = []
        for i in range(L):
            h = delta_A[:, i] * h + delta_B_u[:, i]            # [batch, D_inner, d_state]
            y_i = torch.einsum('bdn,bn->bd', h, C_ssm[:, i])  # [batch, D_inner]
            ys.append(y_i)

        return torch.stack(ys, dim=1)                           # [batch, L, D_inner]


class FastMamba(nn.Module):
    """纯 PyTorch Mamba 序列编码器

    由 num_layers 个 MambaBlock 堆叠而成，替代 HuggingFace 版本。
    零外部依赖，支持 torch.compile 加速。
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1,
                 d_state=16, d_conv=4, expand=2, dropout=0.1,
                 per_position=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.per_position = per_position

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.layers = nn.ModuleList([
            MambaBlock(hidden_dim, d_state, d_conv, expand, dropout=dropout if i < num_layers - 1 else 0.0)
            for i in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(hidden_dim)

        if per_position:
            self.output_proj = nn.Linear(hidden_dim, output_dim)
        else:
            self.output_proj = nn.Linear(hidden_dim, output_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_out(x)

        if self.per_position:
            out = self.output_proj(self.dropout(x))
            return out.reshape(out.size(0), -1)
        else:
            h = x.mean(dim=1)
            h = self.dropout(h)
            return self.output_proj(h)


# ===========================================================================
# RWKV-4 — 简化实现（纯 PyTorch，从零训练）
# ===========================================================================


class RWKV4Block(nn.Module):
    """简化版 RWKV-4 块：time-mixing (WKV) + channel-mixing (FFN)

    参照 RWKV-4 架构设计，用于小规模实验的从零训练。
    核心机制：token shift + 可学习衰减 wkv 注意力 + squared ReLU FFN。
    """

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
        """Token shift: mix current token with previous along sequence dim."""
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

        # 可学习衰减参数
        w = torch.exp(-torch.exp(self.time_decay))          # [D] per-channel decay
        u = self.time_first                                  # [D] first-term bonus

        # 逐位置循环扫描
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
    """RWKV-4 序列编码器，用于分类/回归任务。

    堆叠多个 RWKV4Block，输出经 LayerNorm + mean pooling + 线性投影。
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1,
                 dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()

        self.blocks = nn.ModuleList([
            RWKV4Block(hidden_dim, dropout=dropout if i < num_layers - 1 else 0.0)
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
        h = x.mean(dim=1)        # 池化所有位置
        h = self.dropout(h)
        return self.output_proj(h)


# ---------------------------------------------------------------------------
# 任务包装器
# ---------------------------------------------------------------------------

class CopyTaskModel(nn.Module):
    """复制任务模型：输入整数序列 -> 编码器 -> 输出相同整数序列"""

    def __init__(self, encoder, vocab_size, embed_dim, output_len):
        super().__init__()
        self.encoder = encoder
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.output_len = output_len
        self.vocab_size = vocab_size

    def forward(self, x):
        x_emb = self.embedding(x)
        output = self.encoder(x_emb)
        return output.view(-1, self.output_len, self.vocab_size)


class AddingProblemModel(nn.Module):
    """加法任务模型"""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        return self.encoder(x)
