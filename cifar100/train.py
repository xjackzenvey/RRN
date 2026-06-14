"""
CIFAR-100 图像分类训练脚本

支持模型：
- rrn / rrn_no_res：递归谐振网络（序列模型）
- rnn / lstm：标准循环网络
- vit：简化版 Vision Transformer

用法：
    python train.py --model rrn --embed_dim 128 --state_dim 128 --num_bounces 12
    python train.py --model vit --embed_dim 128 --num_layers 2
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import CIFAR100Dataset, get_transforms
from models import build_encoder, ImageClassifier, ViTSimple, ViTClassifier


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
    parser = argparse.ArgumentParser(description='CIFAR-100 图像分类训练')

    # 数据
    parser.add_argument('--train_parquet', type=str,
                        default='../datasets/cifar-100/cifar100/train-00000-of-00001.parquet')
    parser.add_argument('--test_parquet', type=str,
                        default='../datasets/cifar-100/cifar100/test-00000-of-00001.parquet')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--img_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)

    # 模型
    parser.add_argument('--model', type=str, default='rrn',
                        choices=['rrn', 'rrn_no_res', 'rnn', 'lstm', 'vit'])
    parser.add_argument('--patch_size', type=int, default=2)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--state_dim', type=int, default=128,
                        help='RRN/RNN/LSTM 隐藏层维度')
    parser.add_argument('--num_bounces', type=int, default=12,
                        help='RRN 反弹次数')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='RNN/LSTM/ViT 层数')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='ViT attention heads')
    parser.add_argument('--dropout', type=float, default=0.1)

    # 训练
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    # 输出
    parser.add_argument('--output', type=str, default='results.json')
    parser.add_argument('--silent', action='store_true')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # ------------------------------------------------------------------
    # 数据集
    # ------------------------------------------------------------------
    train_ds = CIFAR100Dataset(args.train_parquet, get_transforms('train', args.img_size))
    test_ds = CIFAR100Dataset(args.test_parquet, get_transforms('test', args.img_size))

    # 从训练集划分验证集（最后 5000 个）
    val_size = 5000
    train_size = len(train_ds) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers, pin_memory=True)

    if not args.silent:
        print(f"训练集: {len(train_subset)} 样本")
        print(f"验证集: {len(val_subset)} 样本")
        print(f"测试集: {len(test_ds)} 样本")

    # ------------------------------------------------------------------
    # 模型
    # ------------------------------------------------------------------
    if args.model == 'vit':
        vit = ViTSimple(
            img_size=args.img_size, patch_size=args.patch_size,
            embed_dim=args.embed_dim, num_heads=args.num_heads,
            num_layers=args.num_layers, num_classes=100, dropout=args.dropout
        )
        model = ViTClassifier(vit)
    else:
        # 序列模型：PatchEmbed + Encoder
        encoder = build_encoder(
            args.model, args.embed_dim, args.state_dim,
            args.num_bounces, args.num_layers, args.dropout
        )
        model = ImageClassifier(
            encoder, img_size=args.img_size, patch_size=args.patch_size,
            in_chans=3, embed_dim=args.embed_dim
        )

    model = model.to(device)
    num_params = count_parameters(model)

    if not args.silent:
        print(f"\n模型: {args.model}")
        print(f"Embed: {args.embed_dim}dim, Patch: {args.patch_size}x{args.patch_size}")
        print(f"参数量: {num_params:,}")

    # ------------------------------------------------------------------
    # 损失 & 优化器
    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

        if not args.silent and (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:3d}/{args.num_epochs}: "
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
