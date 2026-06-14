"""
Phase 2: BERT → RRN 表示蒸馏

Student: Word-RRN (jieba 分词 + embedding + RRN encoder + 投影层)
Teacher: 预计算的 BERT [CLS] embeddings (768-dim)
Loss: MSE(projected_RRN_state, BERT_CLS)

蒸馏完成后，RRN 的表示空间应接近 BERT，可直接用于下游 WSD 分类。
"""

import os
import sys
import json
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dataset_word import build_vocab, load_all_data, build_sense_dict
from dataset_word import WordGlossPairDataset, encode_sentence

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'toys'))
from models import RRN


class DistillStudent(nn.Module):
    """蒸馏学生模型：Word Embedding + RRN Encoder + 投影层 → 768-dim"""

    def __init__(self, vocab_size, embed_dim=256, state_dim=256, num_bounces=12,
                 teacher_dim=768, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = state_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.rrn = RRN(embed_dim, state_dim, num_bounces, state_dim, dropout)
        # 投影到 BERT 空间：state_dim → teacher_dim (768)
        self.proj = nn.Linear(state_dim, teacher_dim)

    def forward(self, x, return_rrn_state=False):
        """
        Args:
            x: [batch, seq_len] word token IDs
            return_rrn_state: 若 True，返回投影前的 RRN 状态
        Returns:
            projected: [batch, teacher_dim]
            (optional) rrn_state: [batch, state_dim]
        """
        x_emb = self.embedding(x)
        x_emb = self.dropout(x_emb)
        rrn_out = self.rrn(x_emb)              # [batch, state_dim] (output_dim=state_dim)
        projected = self.proj(rrn_out)          # [batch, teacher_dim]
        if return_rrn_state:
            return projected, rrn_out
        return projected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher_cache', default='bert_teacher_embeddings.pt')
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--state_dim', type=int, default=256)
    parser.add_argument('--num_bounces', type=int, default=12)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--min_freq', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--output', default='distilled_rrn.pt')
    parser.add_argument('--silent', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ---- 加载 teacher embeddings ----
    cache_path = os.path.join(os.path.dirname(__file__), args.teacher_cache)
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    teacher_emb = cache['embeddings']  # [N, 768] fp16
    teacher_labels = cache['labels']   # [N]
    print(f'Teacher embeddings: {teacher_emb.shape}')

    # ---- 构建 student 输入（word-level token IDs） ----
    # 必须用与 teacher 一致的 sense_dict（所有 splits），确保 pair 顺序一致
    train_data, val_data, test_data = load_all_data()
    sense_dict = build_sense_dict([train_data, val_data, test_data])

    base_dir = os.path.join(os.path.dirname(__file__), '..', 'datasets',
                            'Modern-Chinese-Word-Sense-Annotated-dataset', 'Dataset_ALL')
    data_paths = [os.path.join(base_dir, f) for f in
                  ['train.data.txt', 'val.data.txt', 'test.data.txt']]
    vocab = build_vocab(data_paths, min_freq=args.min_freq)
    print(f'Vocab size: {len(vocab)}')

    # 构建 word-level token IDs（与 teacher 嵌入顺序一致）
    print('Building student token IDs...')
    all_token_ids = []
    idx = 0
    for sentence, target, gold_senses in train_data:
        gold_set = set(gold_senses)
        candidates = set(sense_dict.get(target, {}).keys()) | gold_set
        for sense in candidates:
            token_ids = encode_sentence(sentence, target, sense, vocab, args.max_len)
            all_token_ids.append(token_ids)
            idx += 1

    all_token_ids = torch.stack(all_token_ids)  # [N, max_len]
    print(f'Token IDs: {all_token_ids.shape}')

    # ---- Student 模型 ----
    model = DistillStudent(len(vocab), args.embed_dim, args.state_dim,
                           args.num_bounces, teacher_dim=768, dropout=args.dropout)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_rrn_params = sum(p.numel() for n, p in model.named_parameters() if 'embedding' not in n)
    print(f'Student params: {n_params:,} total, ~{n_rrn_params:,} RRN core')

    # ---- 训练 ----
    dataset = TensorDataset(all_token_ids, teacher_emb)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=4, pin_memory=True)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_loss = float('inf')
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for token_ids, target_emb in loader:
            token_ids = token_ids.to(device)
            target_emb = target_emb.to(device).float()

            pred_emb = model(token_ids)
            loss = loss_fn(pred_emb, target_emb)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * token_ids.size(0)

        scheduler.step()
        avg_loss = total_loss / len(all_token_ids)
        history.append(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # 计算余弦相似度作为质量指标
        if not args.silent or epoch == args.epochs:
            with torch.no_grad():
                sample_idx = torch.randperm(len(all_token_ids))[:1000]
                sample_tokens = all_token_ids[sample_idx].to(device)
                sample_teacher = teacher_emb[sample_idx].to(device).float()
                sample_pred = model(sample_tokens)
                cos_sim = nn.functional.cosine_similarity(sample_pred, sample_teacher, dim=-1).mean()
            print(f'  Epoch {epoch}: mse={avg_loss:.6f}, cos_sim={cos_sim:.4f}, best_mse={best_loss:.6f}')

    # ---- 保存 ----
    model.load_state_dict(best_state)
    out_path = os.path.join(os.path.dirname(__file__), args.output)
    # 仅保存 RRN 核心（embedding + RRN，不含投影层，用于下游微调）
    rrn_state = {
        'embedding.weight': best_state['embedding.weight'].clone(),
    }
    # 复制 RRN 参数
    for k, v in best_state.items():
        if k.startswith('rrn.'):
            rrn_state[k] = v.clone()

    torch.save({
        'rrn_state': rrn_state,
        'state_dim': args.state_dim,
        'num_bounces': args.num_bounces,
        'embed_dim': args.embed_dim,
        'vocab': vocab,
        'best_mse': best_loss,
        'history': history,
        'config': vars(args),
    }, out_path)
    print(f'Distilled RRN saved to {out_path}')
    print(f'Best MSE: {best_loss:.6f}')


if __name__ == '__main__':
    main()
