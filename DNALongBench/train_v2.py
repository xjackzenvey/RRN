"""
DNALongBench v2 training: one-hot pooled features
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
from dataset_v2 import EnhancerTargetDatasetV2


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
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
    return {"acc": acc, "f1": f1, "recall": recall, "precision": precision, "auc": auc}


def build_model(args):
    encoder = build_encoder(
        args.model, args.embed_dim, args.state_dim, args.num_bounces,
        args.num_layers, args.dropout
    )
    model = DNAClassifier(encoder, vocab_size=5, embed_dim=args.embed_dim,
                          dropout=args.dropout, use_embedding=False)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="datasets/dnalongbench/enhancer_target_gene")
    parser.add_argument("--output_dir", type=str, default="DNALongBench")
    parser.add_argument("--model", type=str, default="rrn", choices=["rrn", "rrn_nores", "rnn", "lstm", "transformer"])
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--state_dim", type=int, default=128)
    parser.add_argument("--num_bounces", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--pool_size", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    tsv_path = os.path.join(args.data_dir, "targets", "CRISPRi_EPI_K562_hg19.data.tsv")
    fasta_path = os.path.join(args.data_dir, "seqs", "hg19.fa")

    print("Loading dataset...")
    dataset = EnhancerTargetDatasetV2(
        tsv_path=tsv_path,
        fasta_path=fasta_path,
        max_len=args.max_len,
        pool_size=args.pool_size,
    )
    train_ds, val_ds = dataset.get_train_val(val_ratio=0.15, seed=args.seed)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model}, Params: {total_params:,}")

    # pos_weight
    class_weights = dataset.get_class_weights().to(device)
    pos_weight = class_weights[1] / class_weights[0]
    print(f"pos_weight: {pos_weight.item():.2f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_f1 = 0
    history = {"train_loss": [], "val": []}
    start = time.time()

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["f1"])
        history["train_loss"].append(train_loss)
        history["val"].append(val_metrics)

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {train_loss:.4f} | "
              f"Acc: {val_metrics['acc']:.4f} | F1: {val_metrics['f1']:.4f} | "
              f"Recall: {val_metrics['recall']:.4f} | AUC: {val_metrics['auc']:.4f}")

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), os.path.join(args.output_dir, f"best_{args.model}.pt"))
            print(f"  -> Saved best (F1={best_f1:.4f})")

    print(f"\nBest Val F1: {best_f1:.4f} | Time: {time.time()-start:.1f}s")
    result = {
        "model": args.model,
        "config": vars(args),
        "best_f1": best_f1,
        "history": history,
        "params": total_params,
    }
    with open(os.path.join(args.output_dir, f"val_{args.model}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
