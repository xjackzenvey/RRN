"""
DNALongBench dataset v2: one-hot + avg pool downsampling

Input: DNA sequence -> one-hot [L, 4] -> AvgPool1d(4, stride=4) -> [L//4, 4] float tensor
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}


class EnhancerTargetDatasetV2(Dataset):
    def __init__(
        self,
        tsv_path: str,
        fasta_path: str,
        tss_upstream: int = 3000,
        tss_downstream: int = 3000,
        region_upstream: int = 500,
        region_downstream: int = 500,
        max_len: int = 2048,
        pool_size: int = 4,
    ):
        self.df = pd.read_csv(tsv_path, sep="\t")
        self.max_len = max_len
        self.pool_size = pool_size

        from pyfaidx import Fasta
        self.fasta = Fasta(fasta_path, as_raw=True)

        self.samples = []
        for _, row in self.df.iterrows():
            chrom = str(row["gene_chrom"])
            if chrom not in self.fasta:
                continue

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
            self.samples.append({"seq": full_seq, "label": label, "subset": subset})

    def _encode(self, seq_str: str):
        seq_str = seq_str.upper()
        one_hot = np.zeros((len(seq_str), 4), dtype=np.float32)
        for i, c in enumerate(seq_str):
            if c in BASE_TO_IDX and c != "N":
                one_hot[i, BASE_TO_IDX[c]] = 1.0
        # Pool
        L = one_hot.shape[0]
        target_len = self.max_len * self.pool_size
        if L > target_len:
            start = (L - target_len) // 2
            one_hot = one_hot[start:start + target_len]
        elif L < target_len:
            pad = np.zeros((target_len - L, 4), dtype=np.float32)
            one_hot = np.concatenate([one_hot, pad], axis=0)
        one_hot = one_hot.reshape(self.max_len, self.pool_size, 4).mean(axis=1)
        return torch.from_numpy(one_hot)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = self._encode(s["seq"])
        y = torch.tensor(s["label"], dtype=torch.float)
        return x, y

    def get_train_val(self):
        """使用原始数据划分 (train/valid/test)，返回 train 和 valid"""
        train_samples = [s for s in self.samples if s["subset"] == "train"]
        val_samples = [s for s in self.samples if s["subset"] == "valid"]
        return _SubsetDataset(train_samples, self.max_len, self.pool_size), \
               _SubsetDataset(val_samples, self.max_len, self.pool_size)

    def get_class_weights(self):
        from collections import Counter
        labels = [s["label"] for s in self.samples]
        c = Counter(labels)
        total = len(labels)
        w0 = total / c.get(0, 1)
        w1 = total / c.get(1, 1)
        weights = torch.tensor([w0, w1], dtype=torch.float)
        return weights / weights.sum()


class _SubsetDataset(Dataset):
    def __init__(self, samples, max_len, pool_size):
        self.samples = samples
        self.max_len = max_len
        self.pool_size = pool_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        # Reuse encode logic
        seq_str = s["seq"].upper()
        one_hot = np.zeros((len(seq_str), 4), dtype=np.float32)
        for i, c in enumerate(seq_str):
            if c in BASE_TO_IDX and c != "N":
                one_hot[i, BASE_TO_IDX[c]] = 1.0
        L = one_hot.shape[0]
        target_len = self.max_len * self.pool_size
        if L > target_len:
            start = (L - target_len) // 2
            one_hot = one_hot[start:start + target_len]
        elif L < target_len:
            pad = np.zeros((target_len - L, 4), dtype=np.float32)
            one_hot = np.concatenate([one_hot, pad], axis=0)
        one_hot = one_hot.reshape(self.max_len, self.pool_size, 4).mean(axis=1)
        x = torch.from_numpy(one_hot)
        y = torch.tensor(s["label"], dtype=torch.float)
        return x, y
