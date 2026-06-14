"""
Chinese WSD RRN 训练脚本

GlossBERT-style：二分类 (句子-释义对是否匹配)
"""

import os
import sys
import json
import math
import time
import argparse
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    build_vocab, load_raw_data, load_all_data,
    build_sense_dict, GlossPairDataset, GlossInferenceDataset,
)
from models import RRN, RRNNoResonance


def evaluate_on_dev(model, dev_inference, device, batch_size=256):
    """
    评估验证集 F1：
    对每个 instance，给所有候选义项打分，选取 top-k (k=gold 数量)，
    计算 micro-averaged recall@k（与 count_glossbert_F.py 一致）

    返回：precision@k 分数（等价于该数据集的 F1）
    """
    model.eval()
    total_right = 0
    total_all = 0

    with torch.no_grad():
        for sample in dev_inference:
            token_ids = sample['token_ids'].to(device)       # [num_candidates, max_len]
            gold_set = sample['gold_senses']
            candidates = sample['candidates']
            k = len(gold_set)

            # 分批打分
            all_scores = []
            for i in range(0, len(token_ids), batch_size):
                batch = token_ids[i:i + batch_size]
                logits = model(batch).squeeze(-1)            # [batch]
                scores = torch.sigmoid(logits).cpu().tolist()
                all_scores.extend(scores)

            # 按分数排序，取 top-k
            scored = list(zip(candidates, all_scores))
            scored.sort(key=lambda x: x[1], reverse=True)

            # 计算 top-k accuracy（严格顺序：遇到第一个错误即停止）
            right = 0
            for j in range(min(k, len(scored))):
                if scored[j][0] in gold_set:
                    right += 1
                else:
                    break

            total_right += right
            total_all += k

    score = total_right / total_all if total_all > 0 else 0.0
    model.train()
    return score


def train_one_seed(args, seed):
    """单个随机种子下的训练，返回最佳验证 F1"""

    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- 加载数据 ----
    train_data, val_data, test_data = load_all_data()

    # ---- 构建词表 ----
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'datasets',
                            'Modern-Chinese-Word-Sense-Annotated-dataset', 'Dataset_ALL')
    data_paths = [os.path.join(base_dir, f) for f in
                  ['train.data.txt', 'val.data.txt', 'test.data.txt']]
    vocab = build_vocab(data_paths, min_freq=args.min_freq)

    # ---- 构建义项字典 ----
    sense_dict = build_sense_dict([train_data, val_data, test_data])

    # ---- 训练集（pair 格式） ----
    train_dataset = GlossPairDataset(train_data, sense_dict, vocab, max_len=args.max_len)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)

    # ---- 验证集（inference 格式，用于逐 instance 评估） ----
    val_dataset = GlossInferenceDataset(val_data, sense_dict, vocab, max_len=args.max_len)

    # ---- 模型 ----
    if args.model == 'rrn':
        model = RRN(len(vocab), args.embed_dim, args.state_dim, args.num_bounces, args.dropout)
    else:
        model = RRNNoResonance(len(vocab), args.embed_dim, args.state_dim, args.num_bounces, args.dropout)
    model.to(device)

    # ---- 损失函数与优化器 ----
    # 类别不平衡：正例远少于负例，使用 pos_weight
    n_pos = sum(1 for _, l in train_dataset if l > 0.5)
    n_neg = len(train_dataset) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)]).to(device)

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = 0.0
    best_state = None
    history = {'train_loss': [], 'val_f1': []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for token_ids, labels in train_loader:
            token_ids = token_ids.to(device)
            labels = labels.to(device).float().unsqueeze(-1)

            logits = model(token_ids)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * token_ids.size(0)

        scheduler.step()
        avg_loss = total_loss / len(train_dataset)
        val_f1 = evaluate_on_dev(model, val_dataset, device, batch_size=args.batch_size)

        history['train_loss'].append(avg_loss)
        history['val_f1'].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if not args.silent:
            print(f'  Seed {seed} Epoch {epoch}: loss={avg_loss:.4f}, val_f1={val_f1:.4f}, best={best_val_f1:.4f}')

    model.load_state_dict(best_state)

    return model, vocab, sense_dict, best_val_f1, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='rrn', choices=['rrn', 'rrn_no_res'])
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--state_dim', type=int, default=128)
    parser.add_argument('--num_bounces', type=int, default=12)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--max_len', type=int, default=256)
    parser.add_argument('--min_freq', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--output', default='', help='output JSON file name')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Model: {args.model}, embed={args.embed_dim}, state={args.state_dim}, '
          f'bounces={args.num_bounces}, max_len={args.max_len}')

    all_results = []
    for seed in args.seeds:
        print(f'\n=== Training with seed {seed} ===')
        t0 = time.time()
        model, vocab, sense_dict, best_val_f1, history = train_one_seed(args, seed)
        elapsed = time.time() - t0

        print(f'Seed {seed}: best_val_f1={best_val_f1:.4f}, time={elapsed:.1f}s')

        # ---- 测试集评估 ----
        _, _, test_data = load_all_data()
        test_dataset = GlossInferenceDataset(test_data, sense_dict, vocab, max_len=args.max_len)
        test_score = evaluate_on_dev(model, test_dataset, device, batch_size=args.batch_size)
        print(f'Seed {seed}: test_score={test_score:.4f}')

        all_results.append({
            'seed': seed,
            'best_val_f1': best_val_f1,
            'test_score': test_score,
            'time': elapsed,
        })

        # 保存模型
        if not args.output:
            out_name = f'test_{args.model}.json'
        else:
            out_name = args.output
        model_path = os.path.join(os.path.dirname(__file__),
                                  f'best_{args.model}_seed{seed}.pt')
        torch.save({'model_state': model.state_dict(), 'vocab': vocab,
                    'sense_dict': sense_dict, 'config': vars(args)}, model_path)

    # 汇总
    val_scores = [r['best_val_f1'] for r in all_results]
    test_scores = [r['test_score'] for r in all_results]
    print(f'\n=== Summary ({len(args.seeds)} seeds) ===')
    print(f'Val F1: {val_scores}, Avg={sum(val_scores)/len(val_scores):.4f}')
    print(f'Test F1: {test_scores}, Avg={sum(test_scores)/len(test_scores):.4f}')

    if not args.output:
        out_name = f'test_{args.model}.json'
    else:
        out_name = args.output
    out_path = os.path.join(os.path.dirname(__file__), out_name)

    n_params = sum(p.numel() for p in model.parameters())
    result_json = {
        'model': args.model,
        'embed_dim': args.embed_dim,
        'state_dim': args.state_dim,
        'num_bounces': args.num_bounces,
        'num_params': n_params,
        'seeds': args.seeds,
        'val_f1_mean': sum(val_scores) / len(val_scores),
        'test_f1_mean': sum(test_scores) / len(test_scores),
        'results': all_results,
        'config': vars(args),
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f'Results saved to {out_path}')


if __name__ == '__main__':
    main()
