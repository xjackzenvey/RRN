"""
Kaggle 信用卡欺诈检测训练脚本

在线学习场景：按时间顺序，模型逐一看到新交易并预测。
每个样本看作一个 30 维的序列（1 维 × 30 步）。

支持模型：rrn, rrn_no_res, rnn, lstm, transformer
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader

from dataset import CreditCardFraudDataset
from models import build_encoder, FraudClassifier


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, loader, criterion, optimizer, device, class_weights=None):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        probs = torch.softmax(logits, dim=-1)[:, 1]
        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())

    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return total_loss / len(loader), f1, auc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()

        probs = torch.softmax(logits, dim=-1)[:, 1]
        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    cm = confusion_matrix(all_labels, all_preds)
    # 计算欺诈检出率（Recall for fraud class）
    fraud_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0.0
    fraud_precision = cm[1, 1] / (cm[0, 1] + cm[1, 1]) if (cm[0, 1] + cm[1, 1]) > 0 else 0.0

    return total_loss / len(loader), f1, auc, fraud_recall, fraud_precision, cm


def main():
    parser = argparse.ArgumentParser(description='信用卡欺诈检测训练')

    parser.add_argument('--csv_path', type=str,
                        default='../datasets/kaggle-credit-card/creditcard.csv')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=2)

    # 模型
    parser.add_argument('--model', type=str, default='rrn',
                        choices=['rrn', 'rrn_no_res', 'rnn', 'lstm', 'transformer'])
    parser.add_argument('--embed_dim', type=int, default=64)
    parser.add_argument('--state_dim', type=int, default=64)
    parser.add_argument('--num_bounces', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)

    # 训练
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--use_class_weights', action='store_true',
                        help='使用类别权重处理不平衡')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    # 输出
    parser.add_argument('--output', type=str, default='results.json')
    parser.add_argument('--silent', action='store_true')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    # ------------------------------------------------------------------
    # 数据集（在线学习：按时间切分）
    # ------------------------------------------------------------------
    train_ds = CreditCardFraudDataset(args.csv_path, split='train', normalize=True)
    val_ds = CreditCardFraudDataset(args.csv_path, split='val', normalize=True)
    test_ds = CreditCardFraudDataset(args.csv_path, split='test', normalize=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers, pin_memory=True)

    if not args.silent:
        print(f"训练集: {len(train_ds)} 样本（欺诈率: {train_ds.labels.mean():.4f}）")
        print(f"验证集: {len(val_ds)} 样本（欺诈率: {val_ds.labels.mean():.4f}）")
        print(f"测试集: {len(test_ds)} 样本（欺诈率: {test_ds.labels.mean():.4f}）")

    # 类别权重
    class_weights = None
    if args.use_class_weights:
        weights = train_ds.get_class_weights()
        class_weights = weights.to(device)
        if not args.silent:
            print(f"类别权重: {weights.numpy()}")

    # ------------------------------------------------------------------
    # 模型
    # ------------------------------------------------------------------
    encoder = build_encoder(
        args.model, 1, args.state_dim,
        args.num_bounces, args.num_layers, args.num_heads,
        args.dropout, max_len=30
    )
    model = FraudClassifier(encoder, num_classes=2)
    model = model.to(device)
    num_params = count_parameters(model)

    if not args.silent:
        print(f"\n模型: {args.model}")
        print(f"参数量: {num_params:,}")

    # ------------------------------------------------------------------
    # 损失 & 优化器
    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------
    history = {
        'train_loss': [], 'train_f1': [], 'train_auc': [],
        'val_loss': [], 'val_f1': [], 'val_auc': [], 'val_fraud_recall': [],
    }
    best_val_f1 = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(args.num_epochs):
        train_loss, train_f1, train_auc = train_epoch(
            model, train_loader, criterion, optimizer, device, class_weights
        )
        val_loss, val_f1, val_auc, val_recall, val_precision, _ = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_f1'].append(train_f1)
        history['train_auc'].append(train_auc)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)
        history['val_fraud_recall'].append(val_recall)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), 'best_model.pt')

        if not args.silent and (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1:2d}/{args.num_epochs}: "
                  f"TrainLoss={train_loss:.4f} F1={train_f1:.4f} AUC={train_auc:.4f} | "
                  f"ValLoss={val_loss:.4f} F1={val_f1:.4f} AUC={val_auc:.4f} Recall={val_recall:.4f}")

    elapsed = time.time() - start_time

    # ------------------------------------------------------------------
    # 测试集
    # ------------------------------------------------------------------
    model.load_state_dict(torch.load('best_model.pt', weights_only=True))
    test_loss, test_f1, test_auc, test_recall, test_precision, test_cm = evaluate(
        model, test_loader, criterion, device
    )

    if not args.silent:
        print("\n" + "=" * 60)
        print(f"Best Val F1: {best_val_f1:.4f} (Epoch {best_epoch})")
        print(f"Test  F1: {test_f1:.4f} | AUC: {test_auc:.4f}")
        print(f"Test  Fraud Recall: {test_recall:.4f} | Precision: {test_precision:.4f}")
        print(f"Confusion Matrix:\n{test_cm}")
        print(f"训练时间: {elapsed:.1f}s")
        print(f"参数量: {num_params:,}")

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------
    result = {
        'model': args.model,
        'state_dim': args.state_dim,
        'num_bounces': args.num_bounces,
        'num_layers': args.num_layers,
        'num_params': num_params,
        'num_epochs': args.num_epochs,
        'train_time_sec': elapsed,
        'best_val_f1': best_val_f1,
        'best_epoch': best_epoch,
        'test_f1': test_f1,
        'test_auc': test_auc,
        'test_fraud_recall': test_recall,
        'test_fraud_precision': test_precision,
        'test_cm': test_cm.tolist(),
        'history': history,
        'config': vars(args),
    }

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    if not args.silent:
        print(f"\n结果已保存到 {args.output}")


if __name__ == '__main__':
    main()
