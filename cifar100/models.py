"""
CIFAR-100 图像分类模型

核心思路：将 32x32 图像切成 2x2 patches -> 4个 token，
每个 token 是 (3*2*2)=12 维向量，然后用序列模型处理。

对比模型：
- RRN：递归谐振网络（单状态向量 + 轻量注意力 + sin/cos 谐振）
- RRN-noRes：消融版（去掉谐振）
- RNN-seq：标准 RNN（作为序列模型基线）
- ViT-s：简化版 Vision Transformer（作为 attention 基线）
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================================================================
# 1. Patch Embedding：将图像转为 token 序列
# ========================================================================

class PatchEmbed(nn.Module):
    """图像 -> Patch Tokens

    输入: [batch, 3, H, W]
    输出: [batch, num_patches, embed_dim]
    """

    def __init__(self, img_size=32, patch_size=2, in_chans=3, embed_dim=64):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [batch, 3, 32, 32]
        x = self.proj(x)  # [batch, embed_dim, 16, 16]
        x = x.flatten(2)  # [batch, embed_dim, 256]
        x = x.transpose(1, 2)  # [batch, 256, embed_dim]
        return x


# ========================================================================
# 2. 序列编码器（复用 toys/models.py 的核心逻辑）
# ========================================================================

class RRN(nn.Module):
    """递归谐振网络（序列编码器）"""

    def __init__(self, input_dim, state_dim, num_bounces, output_dim, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_bounces = num_bounces
        self.hidden_dim = state_dim  # 用于 IMDBClassifier 兼容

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
    """RRN 消融版：去掉谐振"""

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
    """标准 RNN（序列模型基线）"""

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
    """标准 LSTM"""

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


# ========================================================================
# 3. ViT 简化版（作为 attention 基线）
# ========================================================================

class ViTSimple(nn.Module):
    """简化版 Vision Transformer

    - 单层 Transformer Encoder（而非原版 12 层）
    - 无预训练
    - 作为"轻量 attention"基线，与 RRN 对比
    """

    def __init__(self, img_size=32, patch_size=2, in_chans=3,
                 embed_dim=128, num_heads=4, mlp_ratio=2,
                 num_layers=2, num_classes=100, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # Transformer Encoder（简化版）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout, activation='gelu',
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # 初始化
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        # x: [batch, 3, 32, 32]
        x = self.patch_embed(x)  # [batch, num_patches, embed_dim]

        # 加 CLS token
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # [batch, num_patches+1, embed_dim]
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.transformer(x)
        x = self.norm(x)
        return self.head(x[:, 0])  # 取 CLS token


# ========================================================================
# 4. 图像分类器包装
# ========================================================================

def build_encoder(model_name, input_dim, state_dim, num_bounces, num_layers, dropout):
    """构建序列编码器"""
    output_dim = 100  # CIFAR-100 fine labels
    if model_name == 'rrn':
        return RRN(input_dim, state_dim, num_bounces, output_dim, dropout)
    elif model_name == 'rrn_no_res':
        return RRNNoResonance(input_dim, state_dim, num_bounces, output_dim, dropout)
    elif model_name == 'rnn':
        return SimpleRNN(input_dim, state_dim, output_dim, num_layers, dropout)
    elif model_name == 'lstm':
        return SimpleLSTM(input_dim, state_dim, output_dim, num_layers, dropout)
    else:
        raise ValueError(f"Unknown model: {model_name}")


class ImageClassifier(nn.Module):
    """图像分类器：PatchEmbed + 序列编码器"""

    def __init__(self, encoder, img_size=32, patch_size=2,
                 in_chans=3, embed_dim=64):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.encoder = encoder

    def forward(self, x):
        # x: [batch, 3, 32, 32]
        tokens = self.patch_embed(x)  # [batch, num_patches, embed_dim]
        logits = self.encoder(tokens)
        return logits


class ViTClassifier(nn.Module):
    """ViT 分类器包装"""

    def __init__(self, vit_model):
        super().__init__()
        self.vit = vit_model

    def forward(self, x):
        return self.vit(x)
