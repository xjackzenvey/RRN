"""
IMDB 电影评论情感分类训练脚本

用法：
    conda activate yrx-amma && python train.py --model rrn --embed_dim 128 --state_dim 128 --num_bounces 12
    conda activate yrx-amma && python train.py --model lstm --embed_dim 128 --state_dim 256 --num_layers 2
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import IMDBDataset, Tokenizer
from models import IMDBClassifier, build_encoder


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        pred = logits.argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()
        pred = logits.argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return total_loss / len(loader), correct / total


def main():
    parser = argparse.ArgumentParser(description='IMDB 情感分类训练')

    # 数据
    parser.add_argument('--train_csv', type=str,
                        default='../datasets/imdb_movie_reviews/IMDB_train.csv')
    parser.add_argument('--val_csv', type=str,
                        default='../datasets/imdb_movie_reviews/IMDB_validation.csv')
    parser.add_argument('--test_csv', type=str,
                        default='../datasets/imdb_movie_reviews/IMDB_test.csv')
    parser.add_argument('--vocab_size', type=int, default=10000)
    parser.add_argument('--max_len', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=64)

    # 模型
    parser.add_argument('--model', type=str, default='rrn',
                        choices=['rrn', 'rrn_no_res', 'rrn_multiband', 'rrn_multiband_nores',
                                 'rnn', 'lstm', 'mamba', 'rwkv4'])
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--state_dim', type=int, default=128)
    parser.add_argument('--num_bounces', type=int, default=12)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.3)

    # 训练
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    # 输出
    parser.add_argument('--vocab_path', type=str, default='vocab.pkl')
    parser.add_argument('--output', type=str, default='results.json')
    parser.add_argument('--silent', action='store_true')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # ------------------------------------------------------------------
    # 词表
    # ------------------------------------------------------------------
    if os.path.exists(args.vocab_path):
        tokenizer = Tokenizer.load(args.vocab_path)
        if not args.silent:
            print(f"从 {args.vocab_path} 加载词表：{len(tokenizer.word2idx)} 个词")
    else:
        tokenizer = Tokenizer(vocab_size=args.vocab_size)
        import pandas as pd
        df = pd.read_csv(args.train_csv)
        tokenizer.fit(df['text'].fillna('').tolist())
        tokenizer.save(args.vocab_path)

    # ------------------------------------------------------------------
    # 数据集
    # ------------------------------------------------------------------
    train_ds = IMDBDataset(args.train_csv, tokenizer, args.max_len, fit_if_needed=False)
    val_ds = IMDBDataset(args.val_csv, tokenizer, args.max_len, fit_if_needed=False)
    test_ds = IMDBDataset(args.test_csv, tokenizer, args.max_len, fit_if_needed=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    if not args.silent:
        print(f"训练集: {len(train_ds)} 样本")
        print(f"验证集: {len(val_ds)} 样本")
        print(f"测试集: {len(test_ds)} 样本")

    # ------------------------------------------------------------------
    # 模型
    # ------------------------------------------------------------------
    encoder = build_encoder(
        args.model, args.embed_dim, args.state_dim,
        args.num_bounces, args.num_layers, args.dropout
    )
    model = IMDBClassifier(
        encoder, vocab_size=len(tokenizer.word2idx),
        embed_dim=args.embed_dim, num_classes=2, dropout=args.dropout
    )
    model = model.to(device)
    num_params = count_parameters(model)

    if not args.silent:
        print(f"\n模型: {args.model}")
        print(f"Embedding: {args.embed_dim}dim, Vocab: {len(tokenizer.word2idx)}")
        print(f"参数量: {num_params:,}")

    # ------------------------------------------------------------------
    # 损失 & 优化器
    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
    }
    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(args.num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), 'best_model.pt')

        if not args.silent and (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1:2d}/{args.num_epochs}: "
                  f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:.4f} | "
                  f"ValLoss={val_loss:.4f} ValAcc={val_acc:.4f}")

    elapsed = time.time() - start_time

    # ------------------------------------------------------------------
    # 测试集
    # ------------------------------------------------------------------
    model.load_state_dict(torch.load('best_model.pt', weights_only=True))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    if not args.silent:
        print("\n" + "=" * 60)
        print(f"Best Val Acc: {best_val_acc:.4f} (Epoch {best_epoch})")
        print(f"Test Acc: {test_acc:.4f}")
        print(f"训练时间: {elapsed:.1f}s")
        print(f"参数量: {num_params:,}")

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------
    result = {
        'model': args.model,
        'embed_dim': args.embed_dim,
        'state_dim': args.state_dim,
        'num_bounces': args.num_bounces,
        'num_layers': args.num_layers,
        'num_params': num_params,
        'num_epochs': args.num_epochs,
        'train_time_sec': elapsed,
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'history': history,
        'config': vars(args),
    }

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    if not args.silent:
        print(f"\n结果已保存到 {args.output}")


if __name__ == '__main__':
    main()
