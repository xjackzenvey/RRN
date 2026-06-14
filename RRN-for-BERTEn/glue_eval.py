"""
GLUE benchmark 评估 — 使用预训练 RRN+BiGRU 作为编码器，逐任务微调

支持：SST-2, CoLA, MRPC, STSB, QQP, MNLI, QNLI, RTE, WNLI
"""

import os
import sys
import json
import math
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score

from tokenizer import load_tokenizer_fast
from models import MLMRRN


# ============================================================================
# GLUE 任务配置
# ============================================================================

GLUE_TASKS = {
    'sst2':  {'type': 'single', 'num_labels': 2, 'metric': 'acc'},
    'cola':  {'type': 'single', 'num_labels': 2, 'metric': 'mcc'},
    'mrpc':  {'type': 'pair',   'num_labels': 2, 'metric': 'acc_f1'},
    'stsb':  {'type': 'pair',   'num_labels': 1, 'metric': 'pearson'},
    'qqp':   {'type': 'pair',   'num_labels': 2, 'metric': 'acc_f1'},
    'mnli':  {'type': 'pair',   'num_labels': 3, 'metric': 'acc'},
    'qnli':  {'type': 'pair',   'num_labels': 2, 'metric': 'acc'},
    'rte':   {'type': 'pair',   'num_labels': 2, 'metric': 'acc'},
    'wnli':  {'type': 'pair',   'num_labels': 2, 'metric': 'acc'},
}


# ============================================================================
# 数据集
# ============================================================================

class GLUEDataset(Dataset):
    PAIR_COLS = {
        'mrpc': ('sentence1', 'sentence2'), 'stsb': ('sentence1', 'sentence2'),
        'wnli': ('sentence1', 'sentence2'), 'rte':  ('sentence1', 'sentence2'),
        'qqp':  ('question1', 'question2'), 'qnli': ('question', 'sentence'),
        'mnli': ('premise', 'hypothesis'),
    }

    def __init__(self, df, task_type, task_name, tokenizer, max_len=128):
        self.samples = []
        cls_id = tokenizer.convert_tokens_to_ids('[CLS]')
        sep_id = tokenizer.convert_tokens_to_ids('[SEP]')
        pad_id = tokenizer.convert_tokens_to_ids('[PAD]')
        col1, col2 = self.PAIR_COLS.get(task_name, ('sentence1', 'sentence2'))

        for _, row in df.iterrows():
            if task_type == 'single':
                text = str(row['sentence'])
                tok = tokenizer.encode(text)
                token_ids = tok if isinstance(tok, list) else tok.ids
                token_ids = token_ids[:max_len - 2]
                input_ids = [cls_id] + token_ids + [sep_id]
            else:
                text1, text2 = str(row[col1]), str(row[col2])
                tok1 = tokenizer.encode(text1)
                tok2 = tokenizer.encode(text2)
                t1 = tok1 if isinstance(tok1, list) else tok1.ids
                t2 = tok2 if isinstance(tok2, list) else tok2.ids
                max_half = (max_len - 3) // 2
                input_ids = [cls_id] + t1[:max_half] + [sep_id] + t2[:max_half] + [sep_id]

            # Pad
            if len(input_ids) > max_len:
                input_ids = input_ids[:max_len]
                input_ids[-1] = sep_id
            pad_len = max_len - len(input_ids)
            input_ids += [pad_id] * pad_len

            label = float(row['label']) if 'label' in row else 0.0
            self.samples.append((torch.tensor(input_ids, dtype=torch.long), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ============================================================================
# 分类器
# ============================================================================

class RRNForClassification(nn.Module):
    def __init__(self, backbone, num_labels, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(backbone.state_dim, backbone.state_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(backbone.state_dim, num_labels if num_labels > 1 else 1),
        )

    def forward(self, input_ids):
        h = self.backbone.get_pooled_output(input_ids)
        return self.classifier(h)


# ============================================================================
# 训练与评估
# ============================================================================

def train_and_eval(task_name, config, backbone, tokenizer, device, args):
    """在单个 GLUE 任务上微调并返回验证集指标"""
    task_config = GLUE_TASKS[task_name]

    # 加载数据
    data_dir = os.path.join(args.data_dir, task_name)
    train_df = pd.read_parquet(os.path.join(data_dir, 'train-00000-of-00001.parquet'))
    # MNLI 的验证集特殊命名
    val_files = [f for f in os.listdir(data_dir) if 'validation' in f]
    if not val_files:
        # 尝试 matched/mismatched 子目录
        sub_dir = os.path.join(data_dir, task_name + '_matched')
        if os.path.exists(sub_dir):
            val_files = [f for f in os.listdir(sub_dir) if 'validation' in f]
            if val_files:
                val_df = pd.read_parquet(os.path.join(sub_dir, val_files[0]))
            else:
                val_df = None
        else:
            val_df = None
    else:
        val_df = pd.read_parquet(os.path.join(data_dir, val_files[0]))

    if val_df is None or len(val_df) == 0:
        return {'error': 'no validation data'}

    # MNLI 匹配/不匹配分别评估
    val_results = {}
    val_splits = [('matched', val_df)]
    # 检查是否有 mismatched
    if task_name == 'mnli':
        mm_dir = os.path.join(data_dir, task_name + '_mismatched')
        if os.path.exists(mm_dir):
            mm_files = [f for f in os.listdir(mm_dir) if 'validation' in f]
            if mm_files:
                val_splits.append(('mismatched', pd.read_parquet(os.path.join(mm_dir, mm_files[0]))))

    train_ds = GLUEDataset(train_df, task_config['type'], task_name, tokenizer, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)

    # 模型
    model = RRNForClassification(backbone, task_config['num_labels'], args.dropout)
    model.to(device)

    # Loss
    if task_config['num_labels'] == 1:
        loss_fn = nn.MSELoss()
    else:
        loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.ft_epochs)

    # 微调
    for epoch in range(1, args.ft_epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, labels in train_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            if task_config['num_labels'] > 1:
                labels = labels.long()

            logits = model(input_ids)
            if task_config['num_labels'] == 1:
                loss = loss_fn(logits.squeeze(-1), labels.float())
            else:
                loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * input_ids.size(0)

        scheduler.step()
        if not args.silent:
            print(f'    {task_name} epoch {epoch}: loss={total_loss/len(train_ds):.4f}')

    # 评估
    model.eval()
    for split_name, val_data in val_splits:
        val_ds = GLUEDataset(val_data, task_config['type'], task_name, tokenizer, args.max_len)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, num_workers=2)

        all_preds, all_labels = [], []
        with torch.no_grad():
            for input_ids, labels in val_loader:
                input_ids = input_ids.to(device)
                logits = model(input_ids)
                if task_config['num_labels'] == 1:
                    preds = logits.squeeze(-1).cpu().numpy()
                    all_preds.extend(preds.tolist())
                else:
                    preds = logits.argmax(-1).cpu().numpy()
                    all_preds.extend(preds.tolist())
                all_labels.extend(labels.numpy().tolist() if hasattr(labels, 'numpy') else [labels])

        metrics = compute_metrics(task_config['metric'], all_preds, all_labels)
        val_results[split_name] = metrics

    return val_results.get('matched', val_results) if len(val_results) == 1 else val_results


def compute_metrics(metric, preds, labels):
    result = {}
    if metric == 'acc':
        result['acc'] = accuracy_score(labels, preds) * 100
    elif metric == 'mcc':
        result['mcc'] = matthews_corrcoef(labels, preds)
    elif metric == 'acc_f1':
        result['acc'] = accuracy_score(labels, preds) * 100
        result['f1'] = f1_score(labels, preds) * 100
    elif metric == 'pearson':
        result['pearson'] = pearsonr(preds, labels)[0]
        result['spearman'] = spearmanr(preds, labels)[0]
    return result


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints_phase2b/final_model.pt')
    parser.add_argument('--tokenizer_path', default='tokenizer.json')
    parser.add_argument('--data_dir', default='/home/yrx/workspace/RRN/datasets/GLUE')
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--ft_epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--tasks', nargs='+', default=list(GLUE_TASKS.keys()))
    parser.add_argument('--output', default='glue_results.json')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 加载 tokenizer
    tokenizer = load_tokenizer_fast(args.tokenizer_path)
    vocab_size = tokenizer.vocab_size

    # 加载预训练 backbone
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = ckpt['config']
    backbone = MLMRRN(
        vocab_size=vocab_size,
        embed_dim=config.get('embed_dim', 512),
        state_dim=config.get('state_dim', 512),
        rnn_dim=config.get('rnn_dim', 512),
        num_bounces=config.get('num_bounces', 16),
        num_rnn_layers=config.get('num_rnn_layers', 3),
        dropout=config.get('dropout', 0.1),
        max_len=config.get('max_len', 256),
    )
    backbone.load_state_dict(ckpt['model_state'], strict=False)
    print(f'Loaded backbone from {args.checkpoint}')

    # 逐任务微调评估
    results = {}
    print(f'\n{"="*70}')
    print(f'GLUE Benchmark — RRN+BiGRU Fine-tuning')
    print(f'{"="*70}')

    for task in args.tasks:
        print(f'\n--- {task.upper()} ---')
        result = train_and_eval(task, config, backbone, tokenizer, device, args)
        results[task] = result
        if isinstance(result, dict) and 'matched' in result:
            r = result['matched']
            print(f'  matched:  {r}')
            if 'mismatched' in result:
                print(f'  mismatched: {result["mismatched"]}')
        else:
            print(f'  {result}')

    # 汇总
    print(f'\n{"="*70}')
    print(f'GLUE Results Summary')
    print(f'{"="*70}')
    print(f'{"Task":<12} {"Metric":<20} {"Score":>10}')
    print(f'{"-"*42}')

    summary = {}
    for task, r in results.items():
        if isinstance(r, dict) and 'matched' in r:
            r = r['matched']
        if not isinstance(r, dict):
            continue
        for metric, score in r.items():
            label = f'{task.upper()}-{metric}'
            print(f'{task.upper():<12} {metric:<20} {score:>10.2f}')
            summary[label] = score

    # 保存
    out_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(out_path, 'w') as f:
        json.dump({'results': results, 'summary': summary, 'config': vars(args)}, f, indent=2)
    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    main()
