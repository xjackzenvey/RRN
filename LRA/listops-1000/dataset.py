"""
LRA ListOps-1000 数据集加载器

任务：解析嵌套的算术表达式（MAX/MIN/MED/SM），输出计算结果（0-9）。
序列长度可达 2000+ tokens，是经典的超长序列测试基准。

输入格式（TSV）：
    Source\tTarget
    ( ( [MAX 1 ) 3 )\t3
"""

import torch
from torch.utils.data import Dataset


class ListOpsTokenizer:
    """ListOps 分词器

    词汇表：'(', ')', '[MAX', '[MIN', '[MED', '[SM', '0'-'9'
    """

    def __init__(self):
        # 预定义词汇表
        vocab = ['<PAD>', '<UNK>', '(', ')'] + \
                ['[MAX', '[MIN', '[MED', '[SM'] + \
                [str(i) for i in range(10)]
        self.word2idx = {w: i for i, w in enumerate(vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        self.vocab_size = len(vocab)
        self.pad_id = self.word2idx['<PAD>']

    def encode(self, text, max_len=2000):
        """空格分词，padding 到 max_len"""
        tokens = text.strip().split()
        ids = [self.word2idx.get(t, self.word2idx['<UNK>']) for t in tokens]
        # 截断或填充
        if len(ids) > max_len:
            ids = ids[:max_len]
        else:
            ids = ids + [self.pad_id] * (max_len - len(ids))
        return ids


class ListOpsDataset(Dataset):
    """ListOps 数据集"""

    def __init__(self, tsv_path, tokenizer, max_len=2000):
        self.tokenizer = tokenizer
        self.max_len = max_len

        self.samples = []
        with open(tsv_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                # 跳过表头
                if i == 0 and line.startswith('Source'):
                    continue
                parts = line.split('\t')
                if len(parts) != 2:
                    continue
                source, target = parts
                try:
                    self.samples.append((source, int(target)))
                except ValueError:
                    continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        source, target = self.samples[idx]
        token_ids = self.tokenizer.encode(source, self.max_len)
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(target, dtype=torch.long)
