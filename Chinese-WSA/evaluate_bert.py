"""
BERT+RRN 完整评估 — Dev / Test / MFS / HFS / Few-shot / Zero-shot

义项频率分组（基于训练集统计）。
"""

import os
import sys
import json
from collections import defaultdict

import torch
from transformers import BertTokenizer

from dataset_bert import (
    load_all_data, build_sense_dict, BERTGlossInferenceDataset,
)
from models_bert import BERTRRN, BERTRRNNoResonance


def evaluate_on_dev(model, dev_dataset, device, eval_batch_size=256):
    """评估 recall@k"""
    model.eval()
    total_right = 0
    total_all = 0

    with torch.no_grad():
        for sample in dev_dataset:
            n_candidates = len(sample['candidates'])
            gold_set = sample['gold_senses']
            candidates = sample['candidates']
            k = len(gold_set)

            all_scores = []
            for i in range(0, n_candidates, eval_batch_size):
                end = min(i + eval_batch_size, n_candidates)
                input_ids = sample['input_ids'][i:end].to(device)
                attention_mask = sample['attention_mask'][i:end].to(device)
                token_type_ids = sample['token_type_ids'][i:end].to(device)

                logits = model(input_ids, attention_mask, token_type_ids).squeeze(-1)
                scores = torch.sigmoid(logits).cpu().tolist()
                all_scores.extend(scores)

            scored = list(zip(candidates, all_scores))
            scored.sort(key=lambda x: x[1], reverse=True)

            right = 0
            for j in range(min(k, len(scored))):
                if scored[j][0] in gold_set:
                    right += 1
                else:
                    break

            total_right += right
            total_all += k

    return total_right / total_all if total_all > 0 else 0.0


def categorize_instances(raw_data, train_sense_freq):
    """对原始数据中的每个 instance 进行分类"""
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


def evaluate_subset(model, instances, sense_dict, tokenizer, max_len, device,
                    batch_size, category=None):
    """评估特定子集"""
    filtered = instances if category is None else \
        [inst for inst in instances if category in inst['categories']]

    if len(filtered) == 0:
        return 0.0, 0

    dataset = BERTGlossInferenceDataset(
        [(i['sentence'], i['target'], list(i['gold_senses'])) for i in filtered],
        sense_dict, tokenizer, max_len,
    )
    score = evaluate_on_dev(model, dataset, device, batch_size)
    return score, len(filtered)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True, nargs='+',
                        help='Path(s) to model .pt files')
    parser.add_argument('--model_type', default='rrn', choices=['rrn', 'rrn_no_res'])
    parser.add_argument('--bert_model', default='google-bert/bert-base-chinese')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--output', default='results_bert.json')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- 加载数据 ----
    train_data, val_data, test_data = load_all_data()

    # ---- 加载 sense_dict（从 meta 文件恢复） ----
    meta_path = os.path.join(os.path.dirname(__file__),
                             f'bert_meta_seed42.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            sense_dict = json.load(f)['sense_dict']
    else:
        sense_dict = build_sense_dict([train_data, val_data, test_data])

    # ---- 训练集义项频率 ----
    train_sense_freq = defaultdict(lambda: defaultdict(int))
    for sentence, target, gold_senses in train_data:
        for g in gold_senses:
            train_sense_freq[target][g] += 1
    train_sense_freq = dict(train_sense_freq)

    # ---- 分类 instances ----
    val_instances = categorize_instances(val_data, train_sense_freq)
    test_instances = categorize_instances(test_data, train_sense_freq)

    # 打印统计
    for split_name, instances in [('Dev', val_instances), ('Test', test_instances)]:
        counts = defaultdict(int)
        for inst in instances:
            for c in inst['categories']:
                counts[c] += 1
        print(f'{split_name} instances: total={len(instances)}, MFS={counts.get("MFS", 0)}, '
              f'HFS={counts.get("HFS", 0)}, Few-shot={counts.get("Few-shot", 0)}, '
              f'Zero-shot={counts.get("Zero-shot", 0)}')

    # ---- 加载 BERT tokenizer ----
    tokenizer = BertTokenizer.from_pretrained(args.bert_model)

    # ---- 从 checkpoint 读取配置 ----
    if args.model_path:
        ckpt = torch.load(args.model_path[0], map_location='cpu', weights_only=False)
        state_dim = ckpt.get('state_dim', 256)
        num_bounces = ckpt.get('num_bounces', 16)
    else:
        state_dim, num_bounces = 256, 16

    categories = ['Dev', 'Test', 'MFS', 'HFS', 'Few-shot', 'Zero-shot']
    all_seed_results = {c: [] for c in categories}

    for model_path in args.model_path:
        print(f'\n--- Evaluating {model_path} ---')
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state_dim = ckpt.get('state_dim', 256)
        num_bounces = ckpt.get('num_bounces', 16)

        if args.model_type == 'rrn':
            model = BERTRRN(args.bert_model, state_dim, num_bounces)
        else:
            model = BERTRRNNoResonance(args.bert_model, state_dim, num_bounces)

        # 只加载 RRN 参数
        model_state = model.state_dict()
        model_state.update(ckpt['model_state'])
        model.load_state_dict(model_state, strict=False)
        model.to(device)
        model.eval()

        # Dev
        score, _ = evaluate_subset(model, val_instances, sense_dict, tokenizer,
                                   256, device, args.batch_size)
        all_seed_results['Dev'].append(score)
        print(f'  Dev: {score*100:.2f}%')

        # Test overall
        score, _ = evaluate_subset(model, test_instances, sense_dict, tokenizer,
                                   256, device, args.batch_size)
        all_seed_results['Test'].append(score)
        print(f'  Test: {score*100:.2f}%')

        # MFS / HFS / Few-shot / Zero-shot
        for cat in ['MFS', 'HFS', 'Few-shot', 'Zero-shot']:
            score, n = evaluate_subset(model, test_instances, sense_dict, tokenizer,
                                       256, device, args.batch_size, category=cat)
            all_seed_results[cat].append(score)
            print(f'  {cat}: {score*100:.2f}% (n={n})')

    # ---- 汇总 ----
    print(f'\n{"="*60}')
    print(f'Final Results ({len(args.model_path)} seeds averaged)')
    print(f'{"="*60}')

    final = {}
    for cat in categories:
        scores = all_seed_results[cat]
        mean = sum(scores) / len(scores) if scores else 0.0
        std = (sum((s - mean)**2 for s in scores) / len(scores))**0.5 if len(scores) > 1 else 0.0
        final[cat] = {'scores': scores, 'mean': mean, 'std': std}

    # 格式化输出
    model_name = f'BERT-{args.model_type.upper()}'
    print(f'{"Model":<14} {"Dev":>8} {"Test":>8} {"MFS":>8} {"HFS":>8} '
          f'{"Few-shot":>8} {"Zero-shot":>8}')
    print(f'{"-"*70}')
    values = [f'{final[c]["mean"]*100:.2f}' for c in categories]
    print(f'{model_name:<14} ' + ' '.join(f'{v:>8}' for v in values))

    output = {
        'model': f'bert_{args.model_type}',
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
