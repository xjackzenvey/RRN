"""
Chinese WSD 数据集 — GlossBERT-style 句子-释义对构建

数据格式（Dataset_ALL/*.data.txt）：
  句子 \t 目标词 \t 词义标签
  多义项用 $$ 分隔

GlossBERT-style 输入格式：
  [CLS] 句子（目标词用 $ 包裹） [SEP] 目标词 : 释义 [SEP]
"""

import os
import random
from collections import defaultdict
import torch
from torch.utils.data import Dataset


PAD_TOKEN, CLS_TOKEN, SEP_TOKEN, DOLLAR_TOKEN = 0, 1, 2, 3
SPECIAL_TOKENS = 4


def build_vocab(data_paths, min_freq=2):
    """构建字符级词表"""
    char_counts = defaultdict(int)
    for path in data_paths:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                glosses_raw = parts[-1]
                target = parts[-2]
                sentence = ' '.join(parts[:-2])
                for ch in sentence:
                    char_counts[ch] += 1
                for ch in target:
                    char_counts[ch] += 1
                for g in glosses_raw.split('$$'):
                    for ch in g:
                        char_counts[ch] += 1

    # 特殊 token: PAD=0, CLS=1, SEP=2, $=3, UNK=4
    vocab = {'<PAD>': PAD_TOKEN, '<CLS>': CLS_TOKEN, '<SEP>': SEP_TOKEN, '$': DOLLAR_TOKEN, '<UNK>': 4}

    # 必须包含的标点符号（即使低频也保留）
    essential_chars = set(' ，。；：、！？""''（）【】《》…—·,.;:!?\\\'\"()[]{}#%&+-*/=<>@')

    idx = 5
    # 先添加 essential chars
    for ch in essential_chars:
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1

    for ch, cnt in sorted(char_counts.items(), key=lambda x: -x[1]):
        if cnt >= min_freq and ch not in vocab:
            vocab[ch] = idx
            idx += 1
    return vocab


def load_raw_data(file_path):
    """加载原始数据，返回 [(sentence, target_word, [gold_senses]), ...]

    数据格式（空格分隔）：sentence target_word labels
    labels 用 $$ 分隔多义项。
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            # 最后一个是 labels, 倒数第二个是 target word
            labels_raw = parts[-1]
            target = parts[-2]
            sentence = ' '.join(parts[:-2])
            gold_senses = [s.strip() for s in labels_raw.split('$$') if s.strip()]
            data.append((sentence, target, gold_senses))
    return data


def build_sense_dict(data_splits):
    """构建 {word: {sense: frequency}} 字典"""
    sense_freq = defaultdict(lambda: defaultdict(int))
    for data in data_splits:
        for sentence, target, gold_senses in data:
            for s in gold_senses:
                sense_freq[target][s] += 1
    # 转换为完全普通 dict（避免序列化问题）
    return {w: dict(freqs) for w, freqs in sense_freq.items()}


def encode_sentence(sentence, target_word, gloss, vocab, max_len):
    """
    编码 GlossBERT-style 输入：
    [CLS] sentence_with_dollar_markers [SEP] target_word : gloss [SEP]

    sentence_with_dollar_markers: 目标词用 $ 包裹
    例如：她的声音异常柔和，像软软的扯$不断$的丝...
    """
    # 标记目标词（用 $ 包裹第一次出现）
    target_pos = sentence.find(target_word)
    if target_pos >= 0:
        marked_sent = sentence[:target_pos] + '$' + target_word + '$' + sentence[target_pos + len(target_word):]
    else:
        marked_sent = '$' + target_word + '$' + sentence

    gloss_text = target_word + ' : ' + gloss

    token_ids = [CLS_TOKEN]
    # 编码句子部分
    for ch in marked_sent:
        token_ids.append(vocab.get(ch, vocab.get('<UNK>', SPECIAL_TOKENS)))
    # SEP
    token_ids.append(SEP_TOKEN)
    # 编码释义部分
    for ch in gloss_text:
        token_ids.append(vocab.get(ch, vocab.get('<UNK>', SPECIAL_TOKENS)))
    # 结尾 SEP
    token_ids.append(SEP_TOKEN)

    # 截断
    if len(token_ids) > max_len:
        token_ids = token_ids[:max_len]
        token_ids[-1] = SEP_TOKEN

    padding_len = max_len - len(token_ids)
    token_ids += [PAD_TOKEN] * padding_len

    return torch.tensor(token_ids, dtype=torch.long)


class GlossPairDataset(Dataset):
    """
    GlossBERT-style 训练数据集。

    对于每个 (句子, 目标词, gold_senses)：
      - 对每个 gold sense: label=1
      - 对非 gold 的候选 sense: label=0

    使用 sense_dict 获取每个目标词的所有候选义项。
    """

    def __init__(self, raw_data, sense_dict, vocab, max_len=256):
        self.vocab = vocab
        self.max_len = max_len
        self.pairs = []

        for sentence, target, gold_senses in raw_data:
            gold_set = set(gold_senses)
            candidates = set(sense_dict.get(target, {}).keys())
            candidates |= gold_set  # 确保 gold 在候选集中

            if len(candidates) == 0:
                continue

            for sense in candidates:
                label = 1.0 if sense in gold_set else 0.0
                token_ids = encode_sentence(sentence, target, sense, vocab, max_len)
                self.pairs.append((token_ids, label))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


class GlossInferenceDataset(Dataset):
    """
    推理数据集：对于每个 (句子, 目标词)，生成所有候选义项的 pair。
    返回 (sentence_idx, token_ids_list, gold_senses, candidate_senses)
    """

    def __init__(self, raw_data, sense_dict, vocab, max_len=256):
        self.vocab = vocab
        self.max_len = max_len
        self.samples = []

        seen_words = defaultdict(set)
        for sentence, target, gold_senses in raw_data:
            candidates = list(sense_dict.get(target, {}).keys())
            # 确保 gold 在候选集中
            gold_set = set(gold_senses)
            candidates_set = set(candidates) | gold_set
            candidates = list(candidates_set)

            if len(candidates) == 0:
                continue

            token_id_list = []
            for sense in candidates:
                token_ids = encode_sentence(sentence, target, sense, vocab, max_len)
                token_id_list.append(token_ids)

            self.samples.append({
                'sent_idx': len(self.samples),
                'token_ids': torch.stack(token_id_list),  # [num_candidates, max_len]
                'gold_senses': gold_set,
                'candidates': candidates,
                'target': target,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def load_all_data():
    """加载训练/验证/测试集"""
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'datasets',
                        'Modern-Chinese-Word-Sense-Annotated-dataset', 'Dataset_ALL')
    train_data = load_raw_data(os.path.join(base, 'train.data.txt'))
    val_data = load_raw_data(os.path.join(base, 'val.data.txt'))
    test_data = load_raw_data(os.path.join(base, 'test.data.txt'))
    return train_data, val_data, test_data
