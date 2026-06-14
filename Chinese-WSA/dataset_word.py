"""
Word-level Chinese WSD 数据集 — jieba 分词 + 词级 embedding

与 char-level 版本的区别：
  - 使用 jieba 对句子和释义进行分词
  - 构建词级词表（而非字符级）
  - 输入格式相同：GlossBERT-style (句子-释义对)
"""

import os
from collections import defaultdict
import torch
from torch.utils.data import Dataset

import jieba

PAD_TOKEN, CLS_TOKEN, SEP_TOKEN, DOLLAR_TOKEN = 0, 1, 2, 3
UNK_TOKEN = 4
SPECIAL_TOKENS = 5


def segment_text(text):
    """用 jieba 分词，返回词列表"""
    return list(jieba.cut(text))


def build_vocab(data_paths, min_freq=3):
    """构建词级词表"""
    word_counts = defaultdict(int)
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

                for w in segment_text(sentence):
                    word_counts[w] += 1
                for w in segment_text(target):
                    word_counts[w] += 1
                for g in glosses_raw.split('$$'):
                    for w in segment_text(g):
                        word_counts[w] += 1

    vocab = {'<PAD>': PAD_TOKEN, '<CLS>': CLS_TOKEN, '<SEP>': SEP_TOKEN,
             '$': DOLLAR_TOKEN, '<UNK>': UNK_TOKEN}
    idx = SPECIAL_TOKENS
    for w, cnt in sorted(word_counts.items(), key=lambda x: -x[1]):
        if cnt >= min_freq and w not in vocab:
            vocab[w] = idx
            idx += 1
    return vocab


def load_raw_data(file_path):
    """加载原始数据"""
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


def encode_sentence(sentence, target_word, gloss, vocab, max_len):
    """
    编码：词级 token 序列
    [CLS] sentence_words_with_dollar [SEP] target_word : gloss_words [SEP]
    """
    # 标记目标词
    target_pos = sentence.find(target_word)
    if target_pos >= 0:
        marked_sent = (sentence[:target_pos] + '$' + target_word + '$'
                       + sentence[target_pos + len(target_word):])
    else:
        marked_sent = '$' + target_word + '$' + sentence

    gloss_text = target_word + ' : ' + gloss

    # 分词
    sent_words = segment_text(marked_sent)
    gloss_words = segment_text(gloss_text)

    token_ids = [CLS_TOKEN]
    for w in sent_words:
        token_ids.append(vocab.get(w, UNK_TOKEN))
    token_ids.append(SEP_TOKEN)
    for w in gloss_words:
        token_ids.append(vocab.get(w, UNK_TOKEN))
    token_ids.append(SEP_TOKEN)

    if len(token_ids) > max_len:
        token_ids = token_ids[:max_len]
        token_ids[-1] = SEP_TOKEN

    padding_len = max_len - len(token_ids)
    token_ids += [PAD_TOKEN] * padding_len

    return torch.tensor(token_ids, dtype=torch.long)


class WordGlossPairDataset(Dataset):
    """词级训练集 — 句子-释义对二分类"""

    def __init__(self, raw_data, sense_dict, vocab, max_len=128):
        self.pairs = []
        for sentence, target, gold_senses in raw_data:
            gold_set = set(gold_senses)
            candidates = set(sense_dict.get(target, {}).keys())
            candidates |= gold_set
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


class WordGlossInferenceDataset(Dataset):
    """词级推理集"""

    def __init__(self, raw_data, sense_dict, vocab, max_len=128):
        self.samples = []
        for sentence, target, gold_senses in raw_data:
            candidates = set(sense_dict.get(target, {}).keys())
            gold_set = set(gold_senses)
            candidates |= gold_set
            if len(candidates) == 0:
                continue
            candidate_list = list(candidates)
            token_id_list = []
            for sense in candidate_list:
                token_ids = encode_sentence(sentence, target, sense, vocab, max_len)
                token_id_list.append(token_ids)

            self.samples.append({
                'sent_idx': len(self.samples),
                'token_ids': torch.stack(token_id_list),
                'gold_senses': gold_set,
                'candidates': candidate_list,
                'target': target,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
