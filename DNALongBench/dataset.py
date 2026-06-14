"""
DNALongBench Enhancer-Target-Gene 数据集加载

任务：给定基因区域 + 候选调控区域，预测是否调控目标基因（positive/negative）
数据格式：
  - targets/*.data.tsv: 包含 gene_chrom/gene_start/gene_end/region_chrom/region_start/region_end/target/subset 等
  - seqs/hg19.fa: 参考基因组 FASTA（由 pyfaidx 索引）

序列构造：
  - 基因区域：TSS ± tss_flank（默认 3000bp）
  - 调控区域：region ± region_flank（默认 500bp）
  - 拼接为：[gene_seq] + [N] + [region_seq]，单碱基整数编码
"""

import os
import math
import numpy as np
import pandas as pd
from collections import Counter

import torch
from torch.utils.data import Dataset


# 单碱基编码
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
VOCAB_SIZE = 5


def encode_sequence(seq_str: str, max_len: int = 8192):
    """将 DNA 字符串编码为整数序列，截断或填充到 max_len"""
    seq_str = seq_str.upper()
    indices = [BASE_TO_IDX.get(c, 4) for c in seq_str]
    if len(indices) > max_len:
        # 两端裁剪，保留中间
        start = (len(indices) - max_len) // 2
        indices = indices[start:start + max_len]
    # padding
    if len(indices) < max_len:
        indices += [4] * (max_len - len(indices))
    return torch.tensor(indices, dtype=torch.long)


class EnhancerTargetDataset(Dataset):
    """
    加载 TSV + FASTA，构造 (sequence, label) 样本
    """
    def __init__(
        self,
        tsv_path: str,
        fasta_path: str,
        tss_upstream: int = 3000,
        tss_downstream: int = 3000,
        region_upstream: int = 500,
        region_downstream: int = 500,
        max_len: int = 8192,
        use_tss: bool = True,
    ):
        self.df = pd.read_csv(tsv_path, sep="\t")
        self.max_len = max_len
        self.use_tss = use_tss

        # 导入 pyfaidx（运行时导入，避免全局依赖）
        from pyfaidx import Fasta
        self.fasta = Fasta(fasta_path, as_raw=True)

        self.samples = []
        for _, row in self.df.iterrows():
            chrom = str(row["gene_chrom"])
            if chrom not in self.fasta:
                continue

            # 计算 TSS 位置
            if row["gene_strand"] == "+":
                tss = int(row["gene_start"])
            else:
                tss = int(row["gene_end"])

            gene_start = max(0, tss - tss_upstream)
            gene_end = tss + tss_downstream
            reg_start = max(0, int(row["region_start"]) - region_upstream)
            reg_end = int(row["region_end"]) + region_downstream

            try:
                gene_seq = str(self.fasta[chrom][gene_start:gene_end]).upper()
                region_seq = str(self.fasta[chrom][reg_start:reg_end]).upper()
            except Exception:
                continue

            full_seq = gene_seq + "N" + region_seq
            label = 1 if row["target"] == "positive" else 0
            subset = row.get("subset", "train")

            self.samples.append({
                "seq": full_seq,
                "label": label,
                "subset": subset,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = encode_sequence(s["seq"], self.max_len)
        y = torch.tensor(s["label"], dtype=torch.float)
        return x, y

    def get_train_val(self, val_ratio=0.15, seed=42):
        """返回 (train_dataset, val_dataset)，使用 stratified split"""
        import numpy as np
        np.random.seed(seed)
        n = len(self.samples)
        indices = np.arange(n)
        np.random.shuffle(indices)

        labels = np.array([s["label"] for s in self.samples])
        pos_idx = indices[labels[indices] == 1]
        neg_idx = indices[labels[indices] == 0]

        n_pos_val = max(1, int(len(pos_idx) * val_ratio))
        n_neg_val = max(1, int(len(neg_idx) * val_ratio))

        val_idx = np.concatenate([pos_idx[:n_pos_val], neg_idx[:n_neg_val]])
        train_idx = np.concatenate([pos_idx[n_pos_val:], neg_idx[n_neg_val:]])

        train_samples = [self.samples[i] for i in train_idx]
        val_samples = [self.samples[i] for i in val_idx]

        train_ds = _SubsetDataset(train_samples, self.max_len)
        val_ds = _SubsetDataset(val_samples, self.max_len)
        return train_ds, val_ds

    def get_class_weights(self):
        labels = [s["label"] for s in self.samples]
        c = Counter(labels)
        total = len(labels)
        w0 = total / c.get(0, 1)
        w1 = total / c.get(1, 1)
        weights = torch.tensor([w0, w1], dtype=torch.float)
        return weights / weights.sum()


class _SubsetDataset(Dataset):
    """内部子集数据集"""
    def __init__(self, samples, max_len):
        self.samples = samples
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = encode_sequence(s["seq"], self.max_len)
        y = torch.tensor(s["label"], dtype=torch.float)
        return x, y
