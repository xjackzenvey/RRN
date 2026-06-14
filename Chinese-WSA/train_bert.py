"""
BERT + RRN 训练脚本 — Chinese WSD

改进项：
  - BERT-base-chinese 预训练编码器
  - RRN 在 BERT hidden states 上做谐振交互
  - 渐进式解冻（先冻结底层，后期解冻）
  - Warmup + CosineAnnealing 学习率调度
  - 大 batch_size（充分利用 GPU 内存）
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
from transformers import BertTokenizer, get_cosine_schedule_with_warmup

from dataset_bert import (
    load_all_data, build_sense_dict,
    BERTGlossPairDataset, BERTGlossInferenceDataset,
)
from models_bert import BERTRRN, BERTRRNNoResonance


def evaluate_on_dev(model, dev_dataset, device, eval_batch_size=256):
    """评估验证集 recall@k（与 count_glossbert_F.py 一致）"""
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

    score = total_right / total_all if total_all > 0 else 0.0
    model.train()
    return score


def save_model(model, path):
    """仅保存 RRN 参数（BERT 完全冻结，使用原始预训练权重）"""
    torch.save({
        'model_state': {k: v.cpu() for k, v in model.state_dict().items()
                        if not k.startswith('bert.')},
        'state_dim': model.state_dim,
        'num_bounces': model.num_bounces,
    }, path)


def train_one_seed(args, seed):
    """单个随机种子的训练"""
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- 加载数据 ----
    train_data, val_data, test_data = load_all_data()
    sense_dict = build_sense_dict([train_data, val_data, test_data])

    # ---- BERT Tokenizer ----
    tokenizer = BertTokenizer.from_pretrained(args.bert_model)

    # ---- 数据集 ----
    train_dataset = BERTGlossPairDataset(train_data, sense_dict, tokenizer,
                                          max_len=args.max_len)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True)

    val_dataset = BERTGlossInferenceDataset(val_data, sense_dict, tokenizer,
                                             max_len=args.max_len)

    # ---- 模型 ----
    if args.model == 'rrn':
        model = BERTRRN(args.bert_model, args.state_dim, args.num_bounces, args.dropout)
    else:
        model = BERTRRNNoResonance(args.bert_model, args.state_dim, args.num_bounces,
                                    args.dropout)

    # 冻结全部 BERT 参数（仅训练 RRN）
    for param in model.bert.parameters():
        param.requires_grad = False
    model.to(device)

    # ---- 损失函数 ----
    n_pos = sum(1 for item in train_dataset if item['label'] > 0.5)
    n_neg = len(train_dataset) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ---- 优化器（仅训练 RRN 参数） ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ---- 训练 ----
    best_val_f1 = 0.0
    best_state = None
    history = {'train_loss': [], 'val_f1': []}
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            labels = batch['label'].to(device).float().unsqueeze(-1)

            logits = model(input_ids, attention_mask, token_type_ids)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * input_ids.size(0)
            global_step += 1

        avg_loss = total_loss / len(train_dataset)
        val_f1 = evaluate_on_dev(model, val_dataset, device, eval_batch_size=args.eval_batch_size)

        history['train_loss'].append(avg_loss)
        history['val_f1'].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()
                          if not k.startswith('bert.')}

        if not args.silent:
            lr_now = scheduler.get_last_lr()[0]
            print(f'  Seed {seed} Epoch {epoch}: loss={avg_loss:.4f}, '
                  f'val_f1={val_f1:.4f}, best={best_val_f1:.4f}, lr={lr_now:.2e}')

    # 恢复最佳 RRN 参数
    current_state = model.state_dict()
    current_state.update(best_state)
    model.load_state_dict(current_state)

    return model, tokenizer, sense_dict, best_val_f1, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='rrn', choices=['rrn', 'rrn_no_res'])
    parser.add_argument('--bert_model', default='google-bert/bert-base-chinese')
    parser.add_argument('--state_dim', type=int, default=256)
    parser.add_argument('--num_bounces', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--max_len', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--eval_batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--output', default='', help='output JSON file name')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Model: BERT(frozen)+RRN, state={args.state_dim}, bounces={args.num_bounces}, '
          f'batch_size={args.batch_size}, BERT frozen, only RRN trained')

    all_results = []
    for seed in args.seeds:
        print(f'\n=== Training with seed {seed} ===')
        t0 = time.time()
        model, tokenizer, sense_dict, best_val_f1, history = train_one_seed(args, seed)
        elapsed = time.time() - t0

        print(f'Seed {seed}: best_val_f1={best_val_f1:.4f}, time={elapsed:.1f}s')

        # 保存模型
        out_name = args.output if args.output else f'test_bert_{args.model}.json'
        model_path = os.path.join(os.path.dirname(__file__),
                                  f'best_bert_{args.model}_seed{seed}.pt')
        save_model(model, model_path)

        # ---- 测试集评估 ----
        _, _, test_data = load_all_data()
        test_dataset = BERTGlossInferenceDataset(test_data, sense_dict, tokenizer,
                                                  max_len=args.max_len)
        test_score = evaluate_on_dev(model, test_dataset, device, args.eval_batch_size)
        print(f'Seed {seed}: test_score={test_score:.4f}')

        all_results.append({
            'seed': seed,
            'best_val_f1': best_val_f1,
            'test_score': test_score,
            'time': elapsed,
            'history': history,
        })

        # 保存 vocab/sense_dict 以便 evaluate.py 使用
        meta_path = os.path.join(os.path.dirname(__file__),
                                 f'bert_meta_seed{seed}.json')
        import json
        with open(meta_path, 'w') as f:
            json.dump({'sense_dict': sense_dict}, f, ensure_ascii=False)

    # 汇总
    val_scores = [r['best_val_f1'] for r in all_results]
    test_scores = [r['test_score'] for r in all_results]
    print(f'\n=== Summary ({len(args.seeds)} seeds) ===')
    print(f'Val F1: {val_scores}, Avg={sum(val_scores)/len(val_scores):.4f}')
    print(f'Test F1: {test_scores}, Avg={sum(test_scores)/len(test_scores):.4f}')

    out_name = args.output if args.output else f'test_bert_{args.model}.json'
    out_path = os.path.join(os.path.dirname(__file__), out_name)

    n_bert_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith('bert.'))
    n_rrn_params = sum(p.numel() for n, p in model.named_parameters()
                       if not n.startswith('bert.'))
    result_json = {
        'model': f'bert_{args.model}',
        'bert_model': args.bert_model,
        'state_dim': args.state_dim,
        'num_bounces': args.num_bounces,
        'bert_params': n_bert_params,
        'rrn_params': n_rrn_params,
        'total_params': n_bert_params + n_rrn_params,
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
