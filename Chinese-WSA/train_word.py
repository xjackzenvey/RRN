"""
Word-level RRN 训练脚本 — Chinese WSD

使用 jieba 分词 + 词级 embedding + RRN（从零训练，无预训练）
"""

import os
import sys
import json
import time
import argparse
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_word import (
    build_vocab, load_all_data, build_sense_dict,
    WordGlossPairDataset, WordGlossInferenceDataset,
)
import torch.nn as nn

# 使用 toys 版本的 RRN（无内置 embedding，接受 input_dim 作为第一参数）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'toys'))
from models import RRN


class WordRRNClassifier(nn.Module):
    """词级 RRN 分类器：Embedding + RRN"""

    def __init__(self, vocab_size, embed_dim, state_dim, num_bounces, dropout=0.1):
        super().__init__()
        self.hidden_dim = state_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.rrn = RRN(embed_dim, state_dim, num_bounces, 1, dropout)

    def forward(self, x):
        x_emb = self.embedding(x)
        x_emb = self.dropout(x_emb)
        return self.rrn(x_emb)


def evaluate_on_dev(model, dev_dataset, device, batch_size=256):
    model.eval()
    total_right, total_all = 0, 0
    with torch.no_grad():
        for sample in dev_dataset:
            token_ids = sample['token_ids'].to(device)
            gold_set = sample['gold_senses']
            candidates = sample['candidates']
            k = len(gold_set)

            all_scores = []
            for i in range(0, len(token_ids), batch_size):
                batch = token_ids[i:i + batch_size]
                logits = model(batch).squeeze(-1)
                all_scores.extend(torch.sigmoid(logits).cpu().tolist())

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

    model.train()
    return total_right / total_all if total_all > 0 else 0.0


def train_one_seed(args, seed):
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_data, val_data, test_data = load_all_data()

    base_dir = os.path.join(os.path.dirname(__file__), '..', 'datasets',
                            'Modern-Chinese-Word-Sense-Annotated-dataset', 'Dataset_ALL')
    data_paths = [os.path.join(base_dir, f) for f in
                  ['train.data.txt', 'val.data.txt', 'test.data.txt']]
    vocab = build_vocab(data_paths, min_freq=args.min_freq)

    sense_dict = build_sense_dict([train_data, val_data, test_data])

    train_dataset = WordGlossPairDataset(train_data, sense_dict, vocab, max_len=args.max_len)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)

    val_dataset = WordGlossInferenceDataset(val_data, sense_dict, vocab, max_len=args.max_len)

    model = WordRRNClassifier(len(vocab), args.embed_dim, args.state_dim,
                              args.num_bounces, args.dropout)
    model.to(device)

    n_pos = sum(1 for _, l in train_dataset if l > 0.5)
    n_neg = len(train_dataset) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1, best_state = 0.0, None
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
        val_f1 = evaluate_on_dev(model, val_dataset, device, args.batch_size)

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
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--state_dim', type=int, default=256)
    parser.add_argument('--num_bounces', type=int, default=12)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--min_freq', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--output', default='test_word_rrn.json')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Model: Word-RRN, embed={args.embed_dim}, state={args.state_dim}, '
          f'bounces={args.num_bounces}, min_freq={args.min_freq}')

    all_results = []
    for seed in args.seeds:
        print(f'\n=== Training with seed {seed} ===')
        t0 = time.time()
        model, vocab, sense_dict, best_val_f1, history = train_one_seed(args, seed)
        elapsed = time.time() - t0

        # 测试集评估
        _, _, test_data = load_all_data()
        test_dataset = WordGlossInferenceDataset(test_data, sense_dict, vocab, max_len=args.max_len)
        test_score = evaluate_on_dev(model, test_dataset, device, args.batch_size)
        print(f'Seed {seed}: best_val_f1={best_val_f1:.4f}, test_score={test_score:.4f}, time={elapsed:.1f}s')

        # 保存模型
        torch.save({
            'model_state': model.state_dict(),
            'vocab': vocab,
            'sense_dict': sense_dict,
            'config': vars(args),
        }, os.path.join(os.path.dirname(__file__), f'best_word_rrn_seed{seed}.pt'))

        all_results.append({
            'seed': seed,
            'best_val_f1': best_val_f1,
            'test_score': test_score,
            'time': elapsed,
            'history': history,
        })

    val_scores = [r['best_val_f1'] for r in all_results]
    test_scores = [r['test_score'] for r in all_results]
    print(f'\n=== Summary ({len(args.seeds)} seeds) ===')
    print(f'Val F1: {val_scores}, Avg={sum(val_scores)/len(val_scores):.4f}')
    print(f'Test F1: {test_scores}, Avg={sum(test_scores)/len(test_scores):.4f}')

    n_params = sum(p.numel() for p in model.parameters())
    out_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model': 'word_rrn',
            'vocab_size': len(vocab),
            'embed_dim': args.embed_dim,
            'state_dim': args.state_dim,
            'num_bounces': args.num_bounces,
            'num_params': n_params,
            'val_f1_mean': sum(val_scores) / len(val_scores),
            'test_f1_mean': sum(test_scores) / len(test_scores),
            'results': all_results,
            'config': vars(args),
        }, f, ensure_ascii=False, indent=2)
    print(f'Results saved to {out_path}')


if __name__ == '__main__':
    main()
