"""
BERT-base-uncased GLUE baseline — 与 RRN 相同的微调设置 (3 epoch, lr=3e-5)

用法:
  python bert_baseline.py --tasks sst2 mrpc mnli qqp qnli rte wnli cola stsb
"""

import os
import json
import argparse
import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import BertTokenizer, BertForSequenceClassification
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score


GLUE_TASKS = {
    'sst2': {'type': 'single', 'num_labels': 2, 'metric': 'acc',
             'cols': ('sentence',)},
    'cola': {'type': 'single', 'num_labels': 2, 'metric': 'mcc',
             'cols': ('sentence',)},
    'mrpc': {'type': 'pair', 'num_labels': 2, 'metric': 'acc_f1',
             'cols': ('sentence1', 'sentence2')},
    'stsb': {'type': 'pair', 'num_labels': 1, 'metric': 'pearson',
             'cols': ('sentence1', 'sentence2')},
    'qqp':  {'type': 'pair', 'num_labels': 2, 'metric': 'acc_f1',
             'cols': ('question1', 'question2')},
    'mnli': {'type': 'pair', 'num_labels': 3, 'metric': 'acc',
             'cols': ('premise', 'hypothesis')},
    'qnli': {'type': 'pair', 'num_labels': 2, 'metric': 'acc',
             'cols': ('question', 'sentence')},
    'rte':  {'type': 'pair', 'num_labels': 2, 'metric': 'acc',
             'cols': ('sentence1', 'sentence2')},
    'wnli': {'type': 'pair', 'num_labels': 2, 'metric': 'acc',
             'cols': ('sentence1', 'sentence2')},
}


class GLUEDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128, task_type='single', cols=('sentence',)):
        self.input_ids, self.attn_mask, self.type_ids, self.labels = [], [], [], []
        for _, row in df.iterrows():
            if task_type == 'single':
                enc = tokenizer(str(row[cols[0]]), max_length=max_len,
                                padding='max_length', truncation=True, return_tensors='pt')
            else:
                enc = tokenizer(str(row[cols[0]]), str(row[cols[1]]), max_length=max_len,
                                padding='max_length', truncation=True, return_tensors='pt')
            self.input_ids.append(enc['input_ids'].squeeze(0))
            self.attn_mask.append(enc['attention_mask'].squeeze(0))
            self.type_ids.append(enc['token_type_ids'].squeeze(0))
            self.labels.append(float(row['label']))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (self.input_ids[idx], self.attn_mask[idx], self.type_ids[idx],
                torch.tensor(self.labels[idx]))


def compute_metrics(metric, preds, labels):
    r = {}
    if metric == 'acc': r['acc'] = accuracy_score(labels, preds) * 100
    elif metric == 'mcc': r['mcc'] = matthews_corrcoef(labels, preds)
    elif metric == 'acc_f1':
        r['acc'] = accuracy_score(labels, preds) * 100
        r['f1'] = f1_score(labels, preds) * 100
    elif metric == 'pearson':
        r['pearson'] = pearsonr(preds, labels)[0]
        r['spearman'] = spearmanr(preds, labels)[0]
    return r


def train_and_eval(task_name, task_config, tokenizer, device, args):
    data_dir = os.path.join(args.data_dir, task_name)
    train_df = pd.read_parquet(os.path.join(data_dir, 'train-00000-of-00001.parquet'))
    # MNLI: validation_matched/mismatched
    val_path = os.path.join(data_dir, 'validation_matched-00000-of-00001.parquet')
    if not os.path.exists(val_path):
        val_path = os.path.join(data_dir, 'validation-00000-of-00001.parquet')
    mm_path = os.path.join(data_dir, 'validation_mismatched-00000-of-00001.parquet')

    train_ds = GLUEDataset(train_df, tokenizer, args.max_len, task_config['type'], task_config['cols'])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

    n_labels = task_config['num_labels']
    model = BertForSequenceClassification.from_pretrained(
        'google-bert/bert-base-uncased', num_labels=n_labels).to(device)
    # 单标签回归任务特殊处理
    is_regression = (n_labels == 1)

    if is_regression:
        loss_fn = torch.nn.MSELoss()
    else:
        loss_fn = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.ft_epochs)

    for epoch in range(1, args.ft_epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, attn, tids, labels in train_loader:
            input_ids, attn, tids = input_ids.to(device), attn.to(device), tids.to(device)
            labels = labels.to(device)
            if not is_regression:
                labels = labels.long()
            logits = model(input_ids, attn, tids).logits
            if is_regression:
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

    # Eval
    model.eval()
    results = {}

    for split_name, val_path_ in [('matched', val_path), ('mismatched', mm_path)]:
        if not os.path.exists(val_path_):
            continue
        val_df = pd.read_parquet(val_path_)
        val_ds = GLUEDataset(val_df, tokenizer, args.max_len, task_config['type'], task_config['cols'])
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, num_workers=2)

        all_preds, all_labels = [], []
        with torch.no_grad():
            for input_ids, attn, tids, labels in val_loader:
                input_ids, attn, tids = input_ids.to(device), attn.to(device), tids.to(device)
                logits = model(input_ids, attn, tids).logits
                if is_regression:
                    all_preds.extend(logits.squeeze(-1).cpu().tolist())
                else:
                    all_preds.extend(logits.argmax(-1).cpu().tolist())
                all_labels.extend(labels.tolist())

        metrics = compute_metrics(task_config['metric'], all_preds, all_labels)
        results[split_name] = metrics

    if len(results) == 1:
        return results['matched']
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='/home/yrx/workspace/RRN/datasets/GLUE')
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--ft_epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--wd', type=float, default=0.01)
    parser.add_argument('--tasks', nargs='+', default=list(GLUE_TASKS.keys()))
    parser.add_argument('--output', default='bert_baseline_glue.json')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'BERT-base-uncased GLUE baseline (same setup as RRN)')

    tokenizer = BertTokenizer.from_pretrained('google-bert/bert-base-uncased')
    results = {}

    print(f'\n{"="*60}')
    for task in args.tasks:
        print(f'\n--- {task.upper()} ---')
        r = train_and_eval(task, GLUE_TASKS[task], tokenizer, device, args)
        results[task] = r
        if isinstance(r, dict) and 'matched' in r:
            print(f'  matched: {r["matched"]}')
            if 'mismatched' in r:
                print(f'  mismatched: {r["mismatched"]}')
        else:
            print(f'  {r}')

    # Summary
    print(f'\n{"="*60}')
    print(f'{"Task":<12} {"Metric":<20} {"BERT":>10} {"RRN":>10}')
    print(f'{"-"*52}')
    rrn = {'SST2-acc': 75.0, 'COLA-mcc': 0.0, 'MRPC-acc': 70.83, 'MRPC-f1': 82.27,
           'STSB-pearson': 0.05, 'QQP-acc': 78.40, 'MNLI-acc': 54.00,
           'QNLI-acc': 66.47, 'RTE-acc': 54.15, 'WNLI-acc': 42.25}
    summary = {}
    for task, r in results.items():
        if isinstance(r, dict) and 'matched' in r:
            r = r['matched']
        if not isinstance(r, dict):
            continue
        for metric, score in r.items():
            key = f'{task.upper()}-{metric}'
            summary[key] = score
            rrn_score = rrn.get(key, '-')
            print(f'{task.upper():<12} {metric:<20} {score:>10.2f} {rrn_score:>10}')

    out_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(out_path, 'w') as f:
        json.dump({'results': results, 'summary': summary}, f, indent=2)
    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    main()
