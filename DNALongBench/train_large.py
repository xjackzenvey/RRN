"""
DNALongBench Large Model training: much bigger capacity
CNN frontend + larger encoders
"""

import os
import sys
import json
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score

from models import build_encoder
from dataset_v2 import EnhancerTargetDatasetV2


class LargeCNNFrontEnd(nn.Module):
    """Deeper 1D CNN with more channels"""
    def __init__(self, out_dim=512, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=15, padding=7),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=9, padding=4),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(256, out_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, L, 4] -> [B, 4, L]
        x = x.transpose(1, 2)
        x = self.conv1(x)  # [B, 128, L/2]
        x = self.conv2(x)  # [B, 256, L/4]
        x = self.conv3(x)  # [B, out_dim, L/4]
        x = self.dropout(x)
        x = x.transpose(1, 2)  # [B, L/4, out_dim]
        return x


class DNACNNClassifier(nn.Module):
    """CNN frontend + Encoder + classifier"""
    def __init__(self, cnn, encoder, dropout=0.3):
        super().__init__()
        self.cnn = cnn
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(encoder.hidden_dim, 1)

    def forward(self, x):
        x = self.cnn(x)  # [B, L', embed_dim]
        out, _, _ = self.encoder(x)
        out = out.mean(dim=1)
        out = self.fc(self.dropout(out))
        return out.squeeze(-1)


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
    cnn = LargeCNNFrontEnd(out_dim=args.embed_dim, dropout=args.dropout)
    encoder = build_encoder(
        args.model, args.embed_dim, args.state_dim, args.num_bounces,
        args.num_layers, args.dropout
    )
    model = DNACNNClassifier(cnn, encoder, args.dropout)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="datasets/dnalongbench/enhancer_target_gene")
    parser.add_argument("--output_dir", type=str, default="DNALongBench")
    parser.add_argument("--model", type=str, default="rrn", choices=["rrn", "rrn_nores", "rnn", "lstm", "transformer"])
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--state_dim", type=int, default=512)
    parser.add_argument("--num_bounces", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--pool_size", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=30)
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
    train_ds, val_ds = dataset.get_train_val()
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # WeightedRandomSampler
    train_labels = [int(s["label"]) for s in train_ds.samples]
    class_counts = [train_labels.count(0), train_labels.count(1)]
    class_weights = [1.0 / c if c > 0 else 0.0 for c in class_counts]
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model}, Params: {total_params:,}")

    class_weights_t = dataset.get_class_weights().to(device)
    pos_weight = class_weights_t[1] / class_weights_t[0]
    print(f"pos_weight: {pos_weight.item():.2f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = 0
    history = {"train_loss": [], "val": []}
    start = time.time()

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["val"].append(val_metrics)

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {train_loss:.4f} | "
              f"Acc: {val_metrics['acc']:.4f} | F1: {val_metrics['f1']:.4f} | "
              f"Recall: {val_metrics['recall']:.4f} | Precision: {val_metrics['precision']:.4f} | "
              f"AUC: {val_metrics['auc']:.4f}")

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), os.path.join(args.output_dir, f"best_large_{args.model}.pt"))
            print(f"  -> Saved best (F1={best_f1:.4f})")

    print(f"\nBest Val F1: {best_f1:.4f} | Time: {time.time()-start:.1f}s")
    result = {
        "model": args.model,
        "config": vars(args),
        "best_f1": best_f1,
        "history": history,
        "params": total_params,
    }
    with open(os.path.join(args.output_dir, f"val_large_{args.model}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
