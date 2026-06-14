"""
Chinese WSD 完整评估 — Dev / Test / MFS / HFS / Few-shot / Zero-shot

义项频率分组（基于训练集统计）：
  - MFS (Most Frequent Sense): 目标词最高频义项
  - HFS (High Frequency Sense): 训练频率 >= 3
  - Few-shot: 训练频率 1~3
  - Zero-shot: 训练频率 = 0（训练集未出现）

评估指标：micro-averaged recall@k (与 count_glossbert_F.py 一致)
运行多次（默认 3 次）取平均值，与 README 基准表一致。
"""

import os
import sys
import json
import time
import argparse
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from dataset import (
    build_vocab, load_raw_data, load_all_data,
    build_sense_dict, GlossPairDataset, GlossInferenceDataset,
)
from models import RRN, RRNNoResonance
from dataset_bert import BERTGlossInferenceDataset, load_all_data as load_all_data_bert, build_sense_dict as build_sense_dict_bert
from models_bert import BERTRRN, BERTRRNNoResonance
from transformers import BertTokenizer

from train import evaluate_on_dev


def categorize_instances(raw_data, train_sense_freq):
    """
    对原始数据中的每个 instance 进行分类。

    返回：
      instances: [{sentence, target, gold_senses, categories: set of labels}]
      categories: set 包括 'MFS', 'HFS', 'Few-shot', 'Zero-shot'

    一个 instance 可能属于多个类别（例如同时是 MFS 和 HFS）。
    """
    instances = []
    for sentence, target, gold_senses in raw_data:
        cats = set()
        word_freq = train_sense_freq.get(target, {})
        max_freq = max(word_freq.values()) if word_freq else 0

        for g in gold_senses:
            freq = word_freq.get(g, 0)
            if freq == max_freq and max_freq > 0:
                cats.add('MFS')
            if freq >= 3:
                cats.add('HFS')
            if 1 <= freq <= 3:
                cats.add('Few-shot')
            if freq == 0:
                cats.add('Zero-shot')

        instances.append({
            'sentence': sentence,
            'target': target,
            'gold_senses': set(gold_senses),
            'categories': cats,
        })
    return instances


def evaluate_subset(model, instances, sense_dict, vocab, max_len, device, batch_size, category=None):
    """
    评估特定子集。

    若 category 不为 None，仅评估 categories 包含该标签的 instance。
    """
    filtered = instances if category is None else \
        [inst for inst in instances if category in inst['categories']]

    if len(filtered) == 0:
        return 0.0, 0

    # 构建临时 inference dataset
    dataset = GlossInferenceDataset(
        [(i['sentence'], i['target'], list(i['gold_senses'])) for i in filtered],
        sense_dict, vocab, max_len,
    )

    score = evaluate_on_dev(model, dataset, device, batch_size)
    return score, len(filtered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True, nargs='+',
                        help='Path(s) to model .pt files (one per seed)')
    parser.add_argument('--model_type', default='rrn', choices=['rrn', 'rrn_no_res'])
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--output', default='results.json')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- 加载数据 ----
    train_data, val_data, test_data = load_all_data()

    # ---- 训练集义项频率 ----
    train_sense_freq = defaultdict(lambda: defaultdict(int))
    for sentence, target, gold_senses in train_data:
        for g in gold_senses:
            train_sense_freq[target][g] += 1
    train_sense_freq = dict(train_sense_freq)

    # ---- 分类 dev/test instances ----
    val_instances = categorize_instances(val_data, train_sense_freq)
    test_instances = categorize_instances(test_data, train_sense_freq)

    # 打印各类别样本数
    for split_name, instances in [('Dev', val_instances), ('Test', test_instances)]:
        counts = defaultdict(int)
        for inst in instances:
            for c in inst['categories']:
                counts[c] += 1
        print(f'{split_name} instances: total={len(instances)}, MFS={counts.get("MFS", 0)}, '
              f'HFS={counts.get("HFS", 0)}, Few-shot={counts.get("Few-shot", 0)}, '
              f'Zero-shot={counts.get("Zero-shot", 0)}')

    # ---- 逐种子评估 ----
    categories = ['Dev', 'Test', 'MFS', 'HFS', 'Few-shot', 'Zero-shot']
    all_seed_results = {c: [] for c in categories}

    for model_path in args.model_path:
        print(f'\n--- Evaluating {model_path} ---')
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        saved_config = checkpoint.get('config', {})
        vocab = checkpoint['vocab']
        sense_dict = checkpoint['sense_dict']

        # 重建模型
        embed_dim = saved_config.get('embed_dim', 128)
        state_dim = saved_config.get('state_dim', 128)
        num_bounces = saved_config.get('num_bounces', 12)
        dropout = saved_config.get('dropout', 0.3)
        max_len = saved_config.get('max_len', 256)

        if args.model_type == 'rrn':
            model = RRN(len(vocab), embed_dim, state_dim, num_bounces, dropout)
        else:
            model = RRNNoResonance(len(vocab), embed_dim, state_dim, num_bounces, dropout)

        model.load_state_dict(checkpoint['model_state'])
        model.to(device)
        model.eval()

        # Dev
        score, _ = evaluate_subset(model, val_instances, sense_dict, vocab,
                                   max_len, device, args.batch_size)
        all_seed_results['Dev'].append(score)
        print(f'  Dev: {score:.4f}')

        # Test
        score, _ = evaluate_subset(model, test_instances, sense_dict, vocab,
                                   max_len, device, args.batch_size)
        all_seed_results['Test'].append(score)
        print(f'  Test: {score:.4f}')

        # MFS / HFS / Few-shot / Zero-shot on Test set
        for cat in ['MFS', 'HFS', 'Few-shot', 'Zero-shot']:
            score, n = evaluate_subset(model, test_instances, sense_dict, vocab,
                                       max_len, device, args.batch_size, category=cat)
            all_seed_results[cat].append(score)
            print(f'  {cat}: {score:.4f} (n={n})')

    # ---- 汇总 ----
    print(f'\n{"="*60}')
    print(f'Final Results ({len(args.model_path)} seeds averaged)')
    print(f'{"="*60}')
    print(f'{"Category":<12} {"Scores":<40} {"Mean":>8}')
    print(f'{"-"*60}')

    final = {}
    for cat in categories:
        scores = all_seed_results[cat]
        mean_score = sum(scores) / len(scores) if scores else 0.0
        std_score = (sum((s - mean_score)**2 for s in scores) / len(scores))**0.5 if len(scores) > 1 else 0.0
        final[cat] = {'scores': scores, 'mean': mean_score, 'std': std_score}
        score_str = ', '.join(f'{s:.4f}' for s in scores)
        print(f'{cat:<12} [{score_str:<38}] {mean_score*100:>6.2f}%')

    # 格式化输出（与 README 表格一致）
    print(f'\n{"="*60}')
    print('Comparison Table:')
    print(f'{"Model":<12} {"Dev":>8} {"Test":>8} {"MFS":>8} {"HFS":>8} '
          f'{"Few-shot":>8} {"Zero-shot":>8}')
    print(f'{"-"*60}')
    values = []
    for cat in categories:
        values.append(f'{final[cat]["mean"]*100:.2f}')
    model_name = args.model_type.upper()
    print(f'{model_name:<12} ' + ' '.join(f'{v:>8}' for v in values))

    # 保存
    output = {
        'model': args.model_type,
        'num_seeds': len(args.model_path),
        'results': final,
        'table': {cat: f'{final[cat]["mean"]*100:.2f}' for cat in categories},
    }
    out_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f'\nResults saved to {out_path}')


if __name__ == '__main__':
    main()
