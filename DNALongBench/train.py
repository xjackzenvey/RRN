"""
DNALongBench Enhancer-Target-Gene 分类训练脚本
"""

import os
import sys
import json
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score

from models import build_encoder, DNAClassifier
from dataset import EnhancerTargetDataset


def train_epoch(model, loader, criterion, optimizer, device, accumulation_steps=1):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y) / accumulation_steps
        loss.backward()
        if (i + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss.item() * accumulation_steps
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, return_probs=False):
    model.eval()
    all_probs = []
    all_labels = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits)
        all_probs.extend(probs.cpu().numpy().tolist())
        all_labels.extend(y.cpu().numpy().tolist())

    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    labels = [int(l) for l in all_labels]

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    precision = precision_score(labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, all_probs)
    except ValueError:
        auc = 0.0

    if return_probs:
        return {"acc": acc, "f1": f1, "recall": recall, "precision": precision, "auc": auc}, all_probs, labels
    return {"acc": acc, "f1": f1, "recall": recall, "precision": precision, "auc": auc}


def build_model(args):
    encoder = build_encoder(
        args.model, args.embed_dim, args.state_dim, args.num_bounces,
        args.num_layers, args.dropout
    )
    model = DNAClassifier(encoder, vocab_size=5, embed_dim=args.embed_dim, dropout=args.dropout)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="datasets/dnalongbench/enhancer_target_gene")
    parser.add_argument("--output_dir", type=str, default="DNALongBench")
    parser.add_argument("--model", type=str, default="rrn", choices=["rrn", "rrn_nores", "rnn", "lstm", "transformer"])
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--state_dim", type=int, default=64)
    parser.add_argument("--num_bounces", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max_len", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    tsv_path = os.path.join(args.data_dir, "targets", "CRISPRi_EPI_K562_hg19.data.tsv")
    fasta_path = os.path.join(args.data_dir, "seqs", "hg19.fa")

    print("Loading dataset (this may take a while due to FASTA indexing)...")
    dataset = EnhancerTargetDataset(
        tsv_path=tsv_path,
        fasta_path=fasta_path,
        tss_upstream=3000,
        tss_downstream=3000,
        region_upstream=500,
        region_downstream=500,
        max_len=args.max_len,
    )
    train_ds, val_ds = dataset.get_train_val()
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model}, Total params: {total_params:,}")

    # Use Focal Loss for extreme imbalance
    class_weights = dataset.get_class_weights().to(device)
    print(f"Class weights: {class_weights.cpu().numpy()}")
    pos_weight = class_weights[1] / class_weights[0]
    print(f"pos_weight: {pos_weight.item():.2f}")

    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.25, gamma=2.0):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
        def forward(self, inputs, targets):
            bce = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
            pt = torch.exp(-bce)
            focal_weight = self.alpha * (1 - pt) ** self.gamma
            loss = focal_weight * bce
            return loss.mean()

    criterion = FocalLoss(alpha=0.25, gamma=2.0)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_f1 = 0
    history = {"train_loss": [], "val": []}
    start_time = time.time()

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, args.accumulation_steps)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["f1"])

        history["train_loss"].append(train_loss)
        history["val"].append(val_metrics)

        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Acc: {val_metrics['acc']:.4f} | F1: {val_metrics['f1']:.4f} | "
              f"Recall: {val_metrics['recall']:.4f} | Precision: {val_metrics['precision']:.4f} | "
              f"AUC: {val_metrics['auc']:.4f}")

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_path = os.path.join(args.output_dir, f"best_{args.model}.pt")
            torch.save(model.state_dict(), best_path)
            print(f"  -> Saved best model (F1={best_f1:.4f})")

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f}s")
    print(f"Best Val F1: {best_f1:.4f}")

    result = {
        "model": args.model,
        "config": vars(args),
        "best_f1": best_f1,
        "history": history,
        "time": total_time,
        "params": total_params,
    }
    result_path = os.path.join(args.output_dir, f"val_{args.model}.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved results to {result_path}")


if __name__ == "__main__":
    main()
