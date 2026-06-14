"""
HotpotQA 支撑文档二分类数据集

给定 (question, document)，判断该文档是否包含支撑事实。
输入序列: question + [SEP] + doc_title + sentences
输出: 0/1 (是否支撑文档)
"""

import os
import re
import json
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from typing import List, Dict

import torch
from torch.utils.data import Dataset


class Tokenizer:
    """简单的空格分词器（与 IMDB 保持一致）"""
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2}
        self.idx2word = {0: "<PAD>", 1: "<UNK>", 2: "<SEP>"}
        self.fitted = False

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return text.split()

    def fit(self, texts: List[str]):
        counter = Counter()
        for t in texts:
            counter.update(self._tokenize(t))
        most_common = counter.most_common(self.vocab_size - len(self.word2idx))
        for w, _ in most_common:
            if w not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[w] = idx
                self.idx2word[idx] = w
        self.fitted = True

    def encode(self, text: str, max_len: int = 256) -> List[int]:
        tokens = self._tokenize(text)[:max_len]
        ids = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in tokens]
        if len(ids) < max_len:
            ids += [self.word2idx["<PAD>"]] * (max_len - len(ids))
        return ids

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"word2idx": self.word2idx, "idx2word": self.idx2word,
                         "vocab_size": self.vocab_size, "fitted": self.fitted}, f)

    @classmethod
    def load(cls, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        tok = cls(vocab_size=data["vocab_size"])
        tok.word2idx = data["word2idx"]
        tok.idx2word = data["idx2word"]
        tok.fitted = data["fitted"]
        return tok


def load_hotpotqa_parquets(data_dir: str, split: str = "train"):
    """加载 HotpotQA distractor split 的 parquet 文件"""
    distractor_dir = os.path.join(data_dir, "distractor")
    files = sorted([f for f in os.listdir(distractor_dir) if f.startswith(split) and f.endswith(".parquet")])
    dfs = [pd.read_parquet(os.path.join(distractor_dir, f)) for f in files]
    return pd.concat(dfs, ignore_index=True)


def build_texts_for_vocab(df, max_docs_per_sample=10):
    """构建用于构建词表的文本列表"""
    texts = []
    for _, row in df.iterrows():
        texts.append(row["question"])
        ctx = row["context"]
        titles = list(ctx["title"])
        sentences_list = list(ctx["sentences"])
        for i in range(min(len(titles), max_docs_per_sample)):
            doc_text = titles[i] + ". " + " ".join(sentences_list[i])
            texts.append(doc_text)
    return texts


class HotpotQADocDataset(Dataset):
    """
    HotpotQA 支撑文档二分类数据集
    每个样本是一个 (question, document) 对
    """
    def __init__(self, df, tokenizer, max_len=256, max_docs_per_sample=10, seed=None):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.max_docs_per_sample = max_docs_per_sample
        self.samples = []
        if seed is not None:
            np.random.seed(seed)

        for _, row in df.iterrows():
            question = row["question"]
            sf_titles = set(row["supporting_facts"]["title"])
            ctx = row["context"]
            titles = list(ctx["title"])
            sentences_list = list(ctx["sentences"])
            n = min(len(titles), max_docs_per_sample)
            for i in range(n):
                doc_text = titles[i] + ". " + " ".join(sentences_list[i])
                label = 1 if titles[i] in sf_titles else 0
                self.samples.append({
                    "question": question,
                    "doc_text": doc_text,
                    "label": label,
                    "qid": row["id"],
                    "doc_title": titles[i],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        text = s["question"] + " <SEP> " + s["doc_text"]
        token_ids = self.tokenizer.encode(text, self.max_len)
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(s["label"], dtype=torch.float)
