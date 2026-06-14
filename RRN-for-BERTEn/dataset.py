"""
MLM 预训练数据集：从 Parquet 文件读取文本，分块、tokenize、mask。
"""

import os
import random
import torch
from torch.utils.data import IterableDataset, get_worker_info
import pandas as pd
import numpy as np


class MLMPretrainDataset(IterableDataset):
    """
    流式 MLM 数据集：不预先加载全部数据，按需读取和 mask。

    每个 worker 读不同的 Parquet 文件子集，避免重复。
    """

    def __init__(self, data_dir, tokenizer, max_len=256, mask_prob=0.15,
                 files_per_epoch=4, seed=42):
        super().__init__()
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.seed = seed

        # 列出并打乱 Parquet 文件列表
        self.parquet_files = sorted(
            [f for f in os.listdir(data_dir) if f.endswith('.parquet')]
        )
        self.files_per_epoch = min(files_per_epoch, len(self.parquet_files))

        # 预计算特殊 token IDs（兼容 HF PreTrainedTokenizerFast）
        self.mask_token_id = tokenizer.convert_tokens_to_ids("[MASK]")
        self.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
        self.cls_token_id = tokenizer.convert_tokens_to_ids("[CLS]")
        self.sep_token_id = tokenizer.convert_tokens_to_ids("[SEP]")
        self.unk_token_id = tokenizer.convert_tokens_to_ids("[UNK]")

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        # 每个 worker 用不同的随机种子
        worker_seed = self.seed + worker_id * 1000
        random.seed(worker_seed)
        np.random.seed(worker_seed)

        while True:
            # 每轮 epoch 打乱文件顺序
            epoch_files = self.parquet_files.copy()
            random.shuffle(epoch_files)
            epoch_files = epoch_files[:self.files_per_epoch]

            # 每个 worker 分到文件子集
            worker_files = [f for i, f in enumerate(epoch_files)
                           if i % num_workers == worker_id]

            for pf in worker_files:
                filepath = os.path.join(self.data_dir, pf)
                try:
                    df = pd.read_parquet(filepath)
                    texts = df['text'].tolist()
                    random.shuffle(texts)

                    for text in texts:
                        # Tokenize（返回 list of ints）
                        token_ids = self.tokenizer.encode(text)
                        if isinstance(token_ids, list) and len(token_ids) > 0 and isinstance(token_ids[0], list):
                            token_ids = token_ids[0]  # 某些版本返回 [list]

                        # 分块处理
                        chunk_size = self.max_len - 2  # [CLS] + [SEP]
                        for start in range(0, len(token_ids), chunk_size):
                            chunk = token_ids[start:start + chunk_size]
                            if len(chunk) < 20:  # 太短的丢弃
                                continue

                            # 构建输入：[CLS] + chunk + [SEP]
                            seq_len = len(chunk) + 2
                            input_ids = [self.cls_token_id] + chunk + [self.sep_token_id]

                            # Padding
                            padding_len = self.max_len - seq_len
                            input_ids += [self.pad_token_id] * padding_len

                            # MLM masking
                            labels = input_ids.copy()
                            mask_indices = self._select_mask_positions(seq_len)

                            for idx in mask_indices:
                                r = random.random()
                                if r < 0.8:   # 80%: [MASK]
                                    input_ids[idx] = self.mask_token_id
                                elif r < 0.9: # 10%: random token
                                    input_ids[idx] = random.randint(5, self.tokenizer.vocab_size - 1)
                                # else 10%: keep original

                            # Labels: only compute loss on masked positions
                            label_ids = [-100] * self.max_len
                            for idx in mask_indices:
                                label_ids[idx] = labels[idx]

                            yield (
                                torch.tensor(input_ids, dtype=torch.long),
                                torch.tensor(label_ids, dtype=torch.long),
                            )
                except Exception:
                    continue

    def _select_mask_positions(self, seq_len):
        """选取要 mask 的位置（排除 [CLS] 和 [SEP]）"""
        n_mask = max(1, int((seq_len - 2) * self.mask_prob))
        positions = list(range(1, seq_len - 1))  # 排除 [CLS] (0) 和 [SEP] (len-1)
        return random.sample(positions, min(n_mask, len(positions)))


def collate_mlm(batch):
    """标准 collate：堆叠 input_ids 和 labels"""
    input_ids, labels = zip(*batch)
    return torch.stack(input_ids), torch.stack(labels)
