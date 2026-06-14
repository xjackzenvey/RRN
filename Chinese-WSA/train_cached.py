"""
BERT(frozen) + RRN 快速训练 — 使用预计算的 BERT hidden states 缓存

训练速度: ~3h → ~2min (BERT forward 被完全消除)
"""

import os
import json
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_bert import CachedPairDataset, CachedInferenceDataset, load_all_data
from models_bert import CachedRRN, CachedRRNNoResonance
from transformers import get_cosine_schedule_with_warmup


@torch.no_grad()
def evaluate_cached(model, dev_dataset, device, eval_batch_size=256):
    """评估 recall@k — 输入为预计算的 hidden states"""
    model.eval()
    total_right = 0
    total_all = 0

    for sample in dev_dataset:
        hidden_states = sample['hidden']      # [n_cand, max_len, 768] fp16
        attention_mask = sample['mask']       # [n_cand, max_len] bool
        candidates = sample['candidates']
        gold_set = sample['gold_senses']
        k = len(gold_set)
        n_cand = len(candidates)

        all_scores = []
        for i in range(0, n_cand, eval_batch_size):
            batch_hidden = hidden_states[i:i + eval_batch_size].to(device)
            batch_mask = attention_mask[i:i + eval_batch_size].to(device)
            logits = model(batch_hidden, batch_mask).squeeze(-1)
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


def train_one_seed(args, seed):
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- 加载缓存 ----
    out_dir = os.path.dirname(os.path.abspath(__file__))
    train_ds = CachedPairDataset(os.path.join(out_dir, 'cache_train_pairs.pt'))
    val_ds = CachedInferenceDataset(os.path.join(out_dir, 'cache_val_inference.pt'))
    test_ds = CachedInferenceDataset(os.path.join(out_dir, 'cache_test_inference.pt'))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              drop_last=True)  # drop_last 避免最后一个 batch 太小

    # ---- 模型 (仅 RRN 部分，无需 BERT) ----
    if args.model == 'rrn':
        model = CachedRRN(state_dim=args.state_dim, num_bounces=args.num_bounces,
                          dropout=args.dropout)
    else:
        model = CachedRRNNoResonance(state_dim=args.state_dim, num_bounces=args.num_bounces,
                                      dropout=args.dropout)
    model.to(device)

    # ---- 损失 & 优化 ----
    n_pos = sum(1 for i in range(len(train_ds)) if train_ds[i][2] > 0.5)
    n_neg = len(train_ds) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ---- 训练 ----
    best_val_f1 = 0.0
    best_state = None
    history = {'train_loss': [], 'val_f1': []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for hidden, mask, labels in train_loader:
            hidden = hidden.to(device)  # fp16 → GPU
            mask = mask.to(device)
            labels = labels.to(device).float().unsqueeze(-1)

            logits = model(hidden, mask)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * hidden.size(0)

        avg_loss = total_loss / len(train_ds)
        val_f1 = evaluate_cached(model, val_ds, device, args.eval_batch_size)

        history['train_loss'].append(avg_loss)
        history['val_f1'].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if not args.silent:
            lr_now = scheduler.get_last_lr()[0]
            print(f'  Seed {seed} Epoch {epoch}: loss={avg_loss:.4f}, '
                  f'val_f1={val_f1:.4f}, best={best_val_f1:.4f}, lr={lr_now:.2e}')

    model.load_state_dict(best_state)

    # ---- 测试集评估 ----
    model.eval()
    test_score = evaluate_cached(model, test_ds, device, args.eval_batch_size)
    print(f'Seed {seed}: test_score={test_score:.4f}')

    # 保存
    model_path = os.path.join(out_dir, f'best_cached_{args.model}_seed{seed}.pt')
    torch.save({
        'model_state': {k: v.cpu() for k, v in best_state.items()},
        'state_dim': args.state_dim,
        'num_bounces': args.num_bounces,
    }, model_path)

    return model, best_val_f1, test_score, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='rrn', choices=['rrn', 'rrn_no_res'])
    parser.add_argument('--state_dim', type=int, default=256)
    parser.add_argument('--num_bounces', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--eval_batch_size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--output', default='test_cached_rrn.json')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda')
    print(f'Device: {device}')
    print(f'Model: Cached BERT+RRN, state={args.state_dim}, bounces={args.num_bounces}, '
          f'batch_size={args.batch_size}, epochs={args.epochs}')

    all_results = []
    for seed in args.seeds:
        print(f'\n=== Training with seed {seed} ===')
        t0 = time.time()
        model, best_val_f1, test_score, history = train_one_seed(args, seed)
        elapsed = time.time() - t0
        all_results.append({
            'seed': seed,
            'best_val_f1': best_val_f1,
            'test_score': test_score,
            'time': elapsed,
            'history': history,
        })

    # 汇总
    val_scores = [r['best_val_f1'] for r in all_results]
    test_scores = [r['test_score'] for r in all_results]
    times = [r['time'] for r in all_results]
    print(f'\n=== Summary ({len(args.seeds)} seeds) ===')
    print(f'Val F1: {val_scores}, Avg={sum(val_scores)/len(val_scores):.4f}')
    print(f'Test F1: {test_scores}, Avg={sum(test_scores)/len(test_scores):.4f}')
    print(f'Times: {times}, Avg={sum(times)/len(times):.1f}s')

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    n_params = sum(p.numel() for p in model.parameters())
    result_json = {
        'model': f'cached_{args.model}',
        'state_dim': args.state_dim,
        'num_bounces': args.num_bounces,
        'num_params': n_params,
        'seeds': args.seeds,
        'val_f1_mean': sum(val_scores) / len(val_scores),
        'test_f1_mean': sum(test_scores) / len(test_scores),
        'avg_time_sec': sum(times) / len(times),
        'results': all_results,
        'config': vars(args),
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f'Results saved to {out_path}')


if __name__ == '__main__':
    main()
