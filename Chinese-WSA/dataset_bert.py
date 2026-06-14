"""
BERT tokenizer-based Chinese WSD 数据集

使用 BERT tokenizer 编码句子-释义对，输出 input_ids/attention_mask/token_type_ids。
"""

import os
from collections import defaultdict
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer


def load_raw_data(file_path):
    """加载原始数据，返回 [(sentence, target_word, [gold_senses]), ...]"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            labels_raw = parts[-1]
            target = parts[-2]
            sentence = ' '.join(parts[:-2])
            gold_senses = [s.strip() for s in labels_raw.split('$$') if s.strip()]
            data.append((sentence, target, gold_senses))
    return data


def load_all_data():
    """加载训练/验证/测试集"""
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'datasets',
                        'Modern-Chinese-Word-Sense-Annotated-dataset', 'Dataset_ALL')
    train_data = load_raw_data(os.path.join(base, 'train.data.txt'))
    val_data = load_raw_data(os.path.join(base, 'val.data.txt'))
    test_data = load_raw_data(os.path.join(base, 'test.data.txt'))
    return train_data, val_data, test_data


def build_sense_dict(data_splits):
    """构建 {word: {sense: frequency}} 字典"""
    sense_freq = defaultdict(lambda: defaultdict(int))
    for data in data_splits:
        for sentence, target, gold_senses in data:
            for s in gold_senses:
                sense_freq[target][s] += 1
    return {w: dict(freqs) for w, freqs in sense_freq.items()}


class BERTGlossPairDataset(Dataset):
    """
    BERT tokenizer 版本的训练集——句子-释义对二分类。

    对每个 (句子, 目标词, gold_senses)：
      - gold sense → label=1
      - 非 gold 候选 sense → label=0
    """

    def __init__(self, raw_data, sense_dict, tokenizer, max_len=256):
        self.pairs = []

        for sentence, target, gold_senses in raw_data:
            gold_set = set(gold_senses)
            candidates = set(sense_dict.get(target, {}).keys())
            candidates |= gold_set

            if len(candidates) == 0:
                continue

            # 标记目标词
            target_pos = sentence.find(target)
            if target_pos >= 0:
                marked_sent = (sentence[:target_pos] + '$' + target + '$'
                               + sentence[target_pos + len(target):])
            else:
                marked_sent = '$' + target + '$' + sentence

            for sense in candidates:
                label = 1.0 if sense in gold_set else 0.0
                gloss_text = target + ' : ' + sense

                # BERT tokenization
                encoded = tokenizer(
                    marked_sent, gloss_text,
                    max_length=max_len,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt',
                )
                self.pairs.append({
                    'input_ids': encoded['input_ids'].squeeze(0),
                    'attention_mask': encoded['attention_mask'].squeeze(0),
                    'token_type_ids': encoded['token_type_ids'].squeeze(0),
                    'label': label,
                })

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


class BERTGlossInferenceDataset(Dataset):
    """
    推理数据集：每个 instance 的所有候选义项对。
    """

    def __init__(self, raw_data, sense_dict, tokenizer, max_len=256):
        self.samples = []

        for sentence, target, gold_senses in raw_data:
            candidates = set(sense_dict.get(target, {}).keys())
            gold_set = set(gold_senses)
            candidates |= gold_set

            if len(candidates) == 0:
                continue

            target_pos = sentence.find(target)
            if target_pos >= 0:
                marked_sent = (sentence[:target_pos] + '$' + target + '$'
                               + sentence[target_pos + len(target):])
            else:
                marked_sent = '$' + target + '$' + sentence

            candidate_list = list(candidates)
            encoded_list = []
            for sense in candidate_list:
                gloss_text = target + ' : ' + sense
                encoded = tokenizer(
                    marked_sent, gloss_text,
                    max_length=max_len,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt',
                )
                encoded_list.append({
                    'input_ids': encoded['input_ids'].squeeze(0),
                    'attention_mask': encoded['attention_mask'].squeeze(0),
                    'token_type_ids': encoded['token_type_ids'].squeeze(0),
                })

            self.samples.append({
                'sent_idx': len(self.samples),
                'input_ids': torch.stack([e['input_ids'] for e in encoded_list]),
                'attention_mask': torch.stack([e['attention_mask'] for e in encoded_list]),
                'token_type_ids': torch.stack([e['token_type_ids'] for e in encoded_list]),
                'gold_senses': gold_set,
                'candidates': candidate_list,
                'target': target,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# =========================================================================
# 缓存版本：读取预计算的 BERT hidden states，跳过 BERT tokenizer + forward
# =========================================================================

class CachedPairDataset:
    """从预计算缓存加载训练 pair 的 (hidden, mask, label)。"""

    def __init__(self, cache_path):
        data = torch.load(cache_path, map_location='cpu', weights_only=False)
        self.hidden = data['hidden']    # [N, max_len, 768] fp16
        self.mask = data['mask']        # [N, max_len] bool
        self.labels = data['labels']    # [N] float

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.hidden[idx], self.mask[idx], self.labels[idx]


class CachedInferenceDataset:
    """从预计算缓存加载推理 instance 的 (hidden, mask, candidates, gold_senses)。"""

    def __init__(self, cache_path):
        self.samples = torch.load(cache_path, map_location='cpu', weights_only=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
