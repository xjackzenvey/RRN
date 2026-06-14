"""
评估预训练 RRN 的 MLM 性能 + 表示质量（线性探测）
"""

import os
import math
import argparse
import torch
import torch.nn as nn
import pandas as pd
import random
import numpy as np

from tokenizer import load_tokenizer_fast
from models import MLMRRN


def evaluate_mlm(model, tokenizer, data_dir, max_len=256, mask_prob=0.15,
                 n_samples=2000, batch_size=64, device='cuda'):
    """在 hold-out 样本上评估 MLM accuracy"""
    # 选择最后一个 Parquet 文件作为 hold-out（不参与训练）
    parquet_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.parquet')])
    eval_file = parquet_files[-1]  # 第 80 号文件

    df = pd.read_parquet(os.path.join(data_dir, eval_file))
    texts = random.sample(df['text'].tolist(), min(n_samples, len(df)))

    mask_id = tokenizer.convert_tokens_to_ids("[MASK]")
    cls_id = tokenizer.convert_tokens_to_ids("[CLS]")
    sep_id = tokenizer.convert_tokens_to_ids("[SEP]")
    pad_id = tokenizer.convert_tokens_to_ids("[PAD]")
    vocab_size = tokenizer.vocab_size

    model.eval()
    total_correct = 0
    total_tokens = 0
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_inputs, batch_labels = [], []

            for text in batch_texts:
                # HF PreTrainedTokenizerFast.encode() returns list[int]
                token_ids = tokenizer.encode(text)
                if hasattr(token_ids, 'ids'):
                    token_ids = token_ids.ids
                if not isinstance(token_ids, list) or len(token_ids) < 10:
                    continue
                token_ids = token_ids[:max_len - 2]

                token_ids = token_ids[:max_len - 2]
                if len(token_ids) < 5:
                    continue
                L = len(token_ids) + 2  # +CLS, +SEP
                input_ids = [cls_id] + token_ids + [sep_id]
                label_ids = [-100] * L

                # MLM masking (skip CLS and SEP)
                n_mask = max(1, int(len(token_ids) * mask_prob))
                positions = random.sample(range(1, L - 1), min(n_mask, L - 2))
                for idx in positions:
                    orig = input_ids[idx]
                    r = random.random()
                    if r < 0.8:
                        input_ids[idx] = mask_id
                    elif r < 0.9:
                        input_ids[idx] = random.randint(5, vocab_size - 1)
                    label_ids[idx] = orig

                # Pad to max_len
                pad_len = max_len - L
                input_ids += [pad_id] * pad_len
                label_ids += [-100] * pad_len
                batch_inputs.append(input_ids)
                batch_labels.append(label_ids)

            if len(batch_inputs) == 0:
                continue

            inp = torch.tensor(batch_inputs, dtype=torch.long).to(device)
            lbl = torch.tensor(batch_labels, dtype=torch.long).to(device)

            logits = model(inp)
            loss = loss_fn(logits.reshape(-1, vocab_size), lbl.reshape(-1))
            total_loss += loss.item() * len(batch_inputs)

            pred = logits.argmax(-1)
            mask = lbl != -100
            total_correct += (pred[mask] == lbl[mask]).sum().item()
            total_tokens += mask.sum().item()

    acc = total_correct / max(total_tokens, 1) * 100
    avg_loss = total_loss / max(len(texts), 1)
    ppl = math.exp(avg_loss) if avg_loss < 20 else float('inf')

    return {'mlm_acc': acc, 'loss': avg_loss, 'perplexity': ppl}


def evaluate_linear_probe(model, tokenizer, data_dir, device='cuda'):
    """
    线性探测：冻结 RRN，在 [CLS] 位置上训练线性分类器做文本分类。
    使用 Rotten Tomatoes 或简单二分类任务。
    这里用简单的启发式：positive 句子以 "good/great/amazing" 等开头，
    negative 以 "bad/terrible/awful" 开头。仅用于快速验证。
    """
    # 此功能 Phase 2 实现
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='模型 checkpoint 路径')
    parser.add_argument('--tokenizer_path', default='tokenizer.json')
    parser.add_argument('--data_dir', default='/home/yrx/workspace/OpenWebText/plain_text')
    parser.add_argument('--n_samples', type=int, default=2000)
    parser.add_argument('--batch_size', type=int, default=64)
    args = parser.parse_args()

    import math

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Load tokenizer
    tokenizer = load_tokenizer_fast(args.tokenizer_path)
    vocab_size = tokenizer.vocab_size

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt['config']
    model = MLMRRN(
        vocab_size=vocab_size,
        embed_dim=config.get('embed_dim', 256),
        state_dim=config.get('state_dim', 256),
        rnn_dim=config.get('rnn_dim', config.get('state_dim', 256)),
        num_bounces=config.get('num_bounces', 12),
        num_rnn_layers=config.get('num_rnn_layers', 2),
        dropout=config.get('dropout', 0.1),
        max_len=config.get('max_len', 256),
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f'Loaded model from step {ckpt["step"]}')

    # Evaluate MLM
    results = evaluate_mlm(model, tokenizer, args.data_dir,
                           n_samples=args.n_samples, batch_size=args.batch_size,
                           device=device)
    print(f'MLM Accuracy: {results["mlm_acc"]:.2f}%')
    print(f'MLM Loss: {results["loss"]:.4f}')
    print(f'Perplexity: {results["perplexity"]:.2f}')


if __name__ == '__main__':
    main()
