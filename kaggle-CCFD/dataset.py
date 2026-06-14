"""
Kaggle 信用卡欺诈检测数据集加载器

特征：Time + V1-V28 + Amount（共 30 个数值特征）
标签：Class（0=正常，1=欺诈），极度不平衡（欺诈率 0.17%）

在线学习场景：按 Time 顺序，模型逐一看到新交易并预测。
每个样本看作一个 30 维的序列。
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class CreditCardFraudDataset(Dataset):
    """信用卡欺诈检测数据集

    按时间顺序排序，支持在线学习划分（按时间比例切分训练/验证/测试）。
    """

    def __init__(self, csv_path, split='train', train_ratio=0.6, val_ratio=0.2,
                 normalize=True, seed=None):
        """
        Args:
            csv_path: CSV 文件路径
            split: 'train', 'val', 'test'
            train_ratio/val_ratio: 按时间切分比例
            normalize: 是否用训练集统计量标准化
        """
        import pandas as pd
        df = pd.read_csv(csv_path)

        # 按时间排序（模拟在线学习的时间流）
        df = df.sort_values('Time').reset_index(drop=True)

        # 分离特征和标签
        feature_cols = [c for c in df.columns if c not in ['Class']]
        self.features = df[feature_cols].values.astype(np.float32)
        self.labels = df['Class'].values.astype(np.int64)

        n = len(self.features)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        if split == 'train':
            self.features = self.features[:train_end]
            self.labels = self.labels[:train_end]
        elif split == 'val':
            self.features = self.features[train_end:val_end]
            self.labels = self.labels[train_end:val_end]
        else:  # test
            self.features = self.features[val_end:]
            self.labels = self.labels[val_end:]

        self.normalize = normalize
        if normalize:
            # 用训练集的均值和标准差标准化（在线学习设置）
            if split == 'train':
                self.mean = self.features.mean(axis=0)
                self.std = self.features.std(axis=0) + 1e-8
            else:
                # 测试/验证集需要用训练集的统计量
                train_features = df[feature_cols].values[:train_end].astype(np.float32)
                self.mean = train_features.mean(axis=0)
                self.std = train_features.std(axis=0) + 1e-8
            self.features = (self.features - self.mean) / self.std

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        # 把 30 维特征看作长度为 30 的序列，每步 1 维
        x = torch.tensor(self.features[idx], dtype=torch.float32).unsqueeze(-1)  # [30, 1]
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

    def get_class_weights(self):
        """计算类别权重（用于处理不平衡）"""
        counts = np.bincount(self.labels)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(counts)
        return torch.tensor(weights, dtype=torch.float32)
