"""
Phase 3: 蒸馏 RRN 的 WSD 微调

加载 Phase 2 蒸馏得到的 RRN 权重（embedding + RRN encoder），
添加分类头，在 WSD 标签上微调。
"""

import os
import sys
import json
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_word import load_all_data, build_sense_dict
from dataset_word import WordGlossPairDataset, WordGlossInferenceDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'toys'))
from models import RRN


class DistilledRRNClassifier(nn.Module):
    """蒸馏 RRN 分类器：Emedding（蒸馏初始化）+ RRN（蒸馏初始化）+ 分类头"""

    def __init__(self, vocab_size, embed_dim, state_dim, num_bounces,
                 distilled_state, dropout=0.3):
        super().__init__()
        self.hidden_dim = state_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.rrn = RRN(embed_dim, state_dim, num_bounces, 1, dropout)

        # 加载蒸馏权重（跳过 readout 层，因为维度不同）
        self.embedding.weight.data.copy_(distilled_state['embedding.weight'])
        rrn_prefix = 'rrn.'
        skip_keys = {'readout.weight', 'readout.bias'}  # 蒸馏时 output_dim=state_dim，微调时 output_dim=1
        for k, v in distilled_state.items():
            if k.startswith(rrn_prefix):
                target_k = k[len(rrn_prefix):]
                if target_k in skip_keys:
                    continue
                if target_k in dict(self.rrn.named_parameters()):
                    self.rrn.state_dict()[target_k].copy_(v)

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


def train_one_seed(args, distilled, seed):
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_data, val_data, test_data = load_all_data()
    sense_dict = build_sense_dict([train_data, val_data, test_data])
    vocab = distilled['vocab']
    config = distilled['config']

    train_dataset = WordGlossPairDataset(train_data, sense_dict, vocab,
                                          max_len=config.get('max_len', 128))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_dataset = WordGlossInferenceDataset(val_data, sense_dict, vocab,
                                             max_len=config.get('max_len', 128))

    model = DistilledRRNClassifier(
        len(vocab), config['embed_dim'], config['state_dim'],
        config['num_bounces'], distilled['rrn_state'], dropout=args.dropout,
    )
    model.to(device)

    n_pos = sum(1 for _, l in train_dataset if l > 0.5)
    n_neg = len(train_dataset) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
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
    parser.add_argument('--distilled_ckpt', default='distilled_rrn.pt')
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--output', default='test_distilled_rrn.json')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    # 加载蒸馏权重
    ckpt_path = os.path.join(os.path.dirname(__file__), args.distilled_ckpt)
    distilled = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    print(f'Loaded distilled RRN: MSE={distilled["best_mse"]:.6f}')
    print(f'Config: embed={distilled["config"]["embed_dim"]}, '
          f'state={distilled["config"]["state_dim"]}, bounces={distilled["config"]["num_bounces"]}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    all_results = []
    for seed in args.seeds:
        print(f'\n=== Fine-tuning seed {seed} ===')
        t0 = time.time()
        model, vocab, sense_dict, best_val_f1, history = train_one_seed(args, distilled, seed)
        elapsed = time.time() - t0

        _, _, test_data = load_all_data()
        config = distilled['config']
        test_dataset = WordGlossInferenceDataset(test_data, sense_dict, vocab,
                                                  max_len=config.get('max_len', 128))
        test_score = evaluate_on_dev(model, test_dataset, device, args.batch_size)
        print(f'Seed {seed}: val_f1={best_val_f1:.4f}, test={test_score:.4f}, time={elapsed:.1f}s')

        torch.save({
            'model_state': model.state_dict(),
            'vocab': vocab,
            'sense_dict': sense_dict,
        }, os.path.join(os.path.dirname(__file__),
                        f'best_distilled_rrn_seed{seed}.pt'))

        all_results.append({
            'seed': seed,
            'best_val_f1': best_val_f1,
            'test_score': test_score,
            'time': elapsed,
            'history': history,
        })

    val_scores = [r['best_val_f1'] for r in all_results]
    test_scores = [r['test_score'] for r in all_results]
    print(f'\n=== Distilled RRN Summary ({len(args.seeds)} seeds) ===')
    print(f'Val F1: {val_scores}, Avg={sum(val_scores)/len(val_scores):.4f}')
    print(f'Test F1: {test_scores}, Avg={sum(test_scores)/len(test_scores):.4f}')

    n_params = sum(p.numel() for p in model.parameters())
    out_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model': 'distilled_rrn',
            'distilled_mse': distilled['best_mse'],
            'num_params': n_params,
            'val_f1_mean': sum(val_scores) / len(val_scores),
            'test_f1_mean': sum(test_scores) / len(test_scores),
            'results': all_results,
            'config': vars(args),
        }, f, ensure_ascii=False, indent=2)
    print(f'Results saved to {out_path}')


if __name__ == '__main__':
    main()
