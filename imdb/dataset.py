"""
IMDB 电影评论情感分类数据集加载器

使用简单词表（10K词）+ Embedding层训练，max_len=512
"""

import re
import pickle
import torch
from torch.utils.data import Dataset


class Tokenizer:
    """简单的空格分词器（处理原始 IMDB 数据中的 HTML 标签）"""

    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self._fitted = False

    def fit(self, texts):
        """从文本集合构建词表"""
        from collections import Counter
        words = Counter()
        for text in texts:
            tokens = self._tokenize(text)
            words.update(tokens)

        most_common = words.most_common(self.vocab_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        self._fitted = True
        print(f"词表构建完成：{len(self.word2idx)} 个词")

    def _tokenize(self, text):
        """清理 HTML 标签并分词"""
        text = re.sub(r'<[^>]+>', ' ', text)
        tokens = re.findall(r"[a-z]+", text.lower())
        return tokens

    def encode(self, text, max_len=512):
        """将文本转为 token ID 序列，padding 到 max_len"""
        tokens = self._tokenize(text)
        ids = [self.word2idx.get(w, self.word2idx['<UNK>']) for w in tokens]
        if len(ids) > max_len:
            ids = ids[:max_len]
        else:
            ids = ids + [self.word2idx['<PAD>']] * (max_len - len(ids))
        return ids

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return pickle.load(f)


class IMDBDataset(Dataset):
    """IMDB 电影评论二分类数据集"""

    def __init__(self, csv_path, tokenizer, max_len=512, fit_if_needed=True):
        self.max_len = max_len
        self.tokenizer = tokenizer

        import pandas as pd
        df = pd.read_csv(csv_path)
        self.texts = df['text'].fillna('').tolist()
        self.labels = df['label'].astype(int).tolist()

        if fit_if_needed and not tokenizer._fitted:
            tokenizer.fit(self.texts)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        token_ids = self.tokenizer.encode(text, self.max_len)
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)
