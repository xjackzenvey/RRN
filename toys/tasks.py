import torch
from torch.utils.data import Dataset


class CopyTaskDataset(Dataset):
    """复制任务数据集

    任务：输入一个整数序列，输出完全相同的序列。
    例如：输入 [1, 3, 5, 7, 9] -> 输出 [1, 3, 5, 7, 9]

    这个任务非常基础，但能暴露模型是否在"反弹/传播"过程中丢失信息。
    """

    def __init__(self, num_samples, seq_len, vocab_size, seed=None):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        if seed is not None:
            torch.manual_seed(seed)
        # 预生成所有数据（小数据集，直接放内存）
        self.data = torch.randint(0, vocab_size, (num_samples, seq_len))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = self.data[idx]
        y = x.clone()
        return x, y


class AddingProblemDataset(Dataset):
    """加法任务数据集 (Adding Problem)

    经典的长程记忆测试任务。

    输入：一个长度为 seq_len 的序列，每个时间步有两个值：
        - u(t): 在 [0, 1] 均匀分布的随机数
        - m(t): mask，只有两个位置是 1，其余是 0

    输出：两个 mask=1 的位置对应的 u(t) 之和。

    例如：
        u = [0.3, 0.8, 0.1, 0.5, 0.9]
        m = [1,   0,   0,   0,   1  ]
        -> 输出 0.3 + 0.9 = 1.2

    难点：模型必须记住两个远距离的数字，忽略其他无关信息。
    """

    def __init__(self, num_samples, seq_len, noise_std=0.0, seed=None):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.noise_std = noise_std

        if seed is not None:
            torch.manual_seed(seed)

        # 预生成
        self.u = torch.rand(num_samples, seq_len)

        # 为每个样本生成两个不同的 mask 位置
        self.masks = torch.zeros(num_samples, seq_len)
        for i in range(num_samples):
            indices = torch.randperm(seq_len)[:2]
            self.masks[i, indices] = 1.0

        # 计算标签（标签基于原始无噪声的 u）
        self.labels = (self.u * self.masks).sum(dim=1)

        # 可选：给 u 加高斯噪声
        if noise_std > 0:
            self.u = self.u + torch.randn_like(self.u) * noise_std
            self.u = torch.clamp(self.u, 0.0, 1.0 + noise_std * 3)

        # 输入: [num_samples, seq_len, 2]
        self.inputs = torch.stack([self.u, self.masks], dim=-1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]


class AccumulationDataset(Dataset):
    """累积求和任务数据集 (Accumulation Problem)

    任务：输入一串数字（0-9），输出它们的总和。

    例如：
        输入：[3, 1, 4, 1, 5]
        输出：14

    这比 Adding Problem 更难，因为需要累加所有数字。
    理论上需要无限精确的记忆（累加和会越来越大），
    状态向量的有限维度可能饱和。

    可选归一化：输出除以序列长度，缓解动态范围问题。
    """

    def __init__(self, num_samples, seq_len, digit_range=(0, 9), normalize=False, seed=None):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.normalize = normalize

        if seed is not None:
            torch.manual_seed(seed)

        # 生成数字序列 [0, 9]
        lo, hi = digit_range
        self.numbers = torch.randint(lo, hi + 1, (num_samples, seq_len), dtype=torch.float32)

        # 标签：总和
        self.labels = self.numbers.sum(dim=1)

        # 可选归一化
        if normalize:
            self.labels = self.labels / seq_len

        # 输入需要扩展为 [batch, seq_len, 1]（单通道序列）
        self.inputs = self.numbers.unsqueeze(-1) / 10.0  # 缩放到 [0, 1]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]
