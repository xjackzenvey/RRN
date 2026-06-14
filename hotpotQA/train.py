"""
HotpotQA 支撑文档分类训练脚本
"""

import os
import sys
import json
import time
import argparse
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score

from models import build_encoder, DocClassifier
from dataset import Tokenizer, HotpotQADocDataset, load_hotpotqa_parquets, build_texts_for_vocab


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


def get_class_weights(labels):
    counter = Counter(labels)
    total = len(labels)
    weights = torch.tensor([total / counter.get(0, 1), total / counter.get(1, 1)], dtype=torch.float)
    weights = weights / weights.sum()
    return weights


def build_model(args, vocab_size):
    encoder = build_encoder(
        args.model, args.embed_dim, args.state_dim, args.num_bounces,
        args.num_layers, args.dropout
    )
    model = DocClassifier(encoder, vocab_size, args.embed_dim, args.dropout)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="datasets/hotpotQA")
    parser.add_argument("--output_dir", type=str, default="hotpotQA")
    parser.add_argument("--model", type=str, default="rrn", choices=["rrn", "rrn_nores", "rnn", "lstm", "transformer"])
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--state_dim", type=int, default=64)
    parser.add_argument("--num_bounces", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab_size", type=int, default=20000)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    vocab_path = os.path.join(args.output_dir, "vocab.pkl")
    if os.path.exists(vocab_path):
        tokenizer = Tokenizer.load(vocab_path)
        print(f"Loaded vocab from {vocab_path}, size={len(tokenizer.word2idx)}")
    else:
        print("Building tokenizer...")
        df_train_raw = load_hotpotqa_parquets(args.data_dir, split="train")
        texts = build_texts_for_vocab(df_train_raw.head(20000))
        tokenizer = Tokenizer(vocab_size=args.vocab_size)
        tokenizer.fit(texts)
        tokenizer.save(vocab_path)
        print(f"Saved vocab to {vocab_path}, size={len(tokenizer.word2idx)}")

    print("Loading datasets...")
    df_train_raw = load_hotpotqa_parquets(args.data_dir, split="train")
    df_val_raw = load_hotpotqa_parquets(args.data_dir, split="validation")

    train_dataset = HotpotQADocDataset(df_train_raw, tokenizer, max_len=args.max_len)
    val_dataset = HotpotQADocDataset(df_val_raw, tokenizer, max_len=args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    device = torch.device(args.device)
    model = build_model(args, len(tokenizer.word2idx)).to(device)

    all_labels = [int(s["label"]) for s in train_dataset.samples]
    class_weights = get_class_weights(all_labels).to(device)
    print(f"Class weights: {class_weights.cpu().numpy()}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights[1] / class_weights[0])

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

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
              f"Recall: {val_metrics['recall']:.4f} | AUC: {val_metrics['auc']:.4f}")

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
    }
    result_path = os.path.join(args.output_dir, f"val_{args.model}.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved results to {result_path}")


if __name__ == "__main__":
    main()
