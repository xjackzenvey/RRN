"""
RRN MLM 预训练脚本（支持 DDP 多卡）

用法（单卡）：
  python train.py --data_dir ... --tokenizer_path tokenizer.json

用法（多卡，2 卡为例）：
  torchrun --nproc_per_node=2 train.py --data_dir ... --tokenizer_path tokenizer.json

Phase 1: 使用前 4 个 Parquet 文件（~400K docs），验证 MLM 收敛。
"""

import os
import sys
import json
import time
import argparse
import math

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR

from tokenizer import load_tokenizer_fast
from dataset import MLMPretrainDataset, collate_mlm
from models import MLMRRN


def setup_ddp():
    """初始化分布式训练环境"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group('nccl', rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    else:
        return 0, 1, 0


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def main():
    parser = argparse.ArgumentParser()
    # 数据
    parser.add_argument('--data_dir', default='/home/yrx/workspace/OpenWebText/plain_text')
    parser.add_argument('--tokenizer_path', default='tokenizer.json')
    parser.add_argument('--max_len', type=int, default=256)
    parser.add_argument('--mask_prob', type=float, default=0.15)
    parser.add_argument('--files_per_epoch', type=int, default=4,
                        help='每 epoch 使用的 Parquet 文件数 (Phase 1: 4)')

    # 模型
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--state_dim', type=int, default=256)
    parser.add_argument('--rnn_dim', type=int, default=None,
                        help='GRU hidden dim (default: same as state_dim)')
    parser.add_argument('--num_rnn_layers', type=int, default=2)
    parser.add_argument('--num_bounces', type=int, default=12)
    parser.add_argument('--dropout', type=float, default=0.1)

    # 训练
    parser.add_argument('--batch_size', type=int, default=64,
                        help='每 GPU 的 batch size')
    parser.add_argument('--steps_per_epoch', type=int, default=2000,
                        help='每 epoch 的训练步数')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_steps', type=int, default=500)
    parser.add_argument('--grad_accum', type=int, default=2)

    # 日志与保存
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--eval_interval', type=int, default=500)
    parser.add_argument('--save_dir', default='checkpoints')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # ---- DDP setup ----
    rank, world_size, local_rank = setup_ddp()
    device = torch.device(f'cuda:{local_rank}')
    is_main = is_main_process()

    if is_main:
        print(f'=== RRN MLM Pre-training (Phase 1) ===')
        print(f'World size: {world_size}, Files/epoch: {args.files_per_epoch}')
        print(f'Model: embed={args.embed_dim}, state={args.state_dim}, '
              f'rnn={args.rnn_dim or args.state_dim}, bounces={args.num_bounces}, '
              f'rnn_layers={args.num_rnn_layers}')

    torch.manual_seed(args.seed + rank)

    # ---- Tokenizer ----
    tokenizer = load_tokenizer_fast(args.tokenizer_path)
    vocab_size = tokenizer.vocab_size
    if is_main:
        print(f'Vocab size: {vocab_size}')

    # ---- 模型 ----
    rnn_dim = args.rnn_dim or args.state_dim
    model = MLMRRN(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        state_dim=args.state_dim,
        rnn_dim=rnn_dim,
        num_bounces=args.num_bounces,
        num_rnn_layers=args.num_rnn_layers,
        dropout=args.dropout,
        max_len=args.max_len,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f'Params: {n_params:,}')

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # ---- 数据集 ----
    dataset = MLMPretrainDataset(
        data_dir=args.data_dir,
        tokenizer=tokenizer,
        max_len=args.max_len,
        mask_prob=args.mask_prob,
        files_per_epoch=args.files_per_epoch,
        seed=args.seed,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=collate_mlm,
        num_workers=2,
        pin_memory=True,
        prefetch_factor=2,
    )

    # ---- Optimizer & Scheduler ----
    raw_model = model.module if isinstance(model, DDP) else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay,
                                  betas=(0.9, 0.98))
    total_steps = args.steps_per_epoch * args.epochs

    def lr_lambda(step):
        # Linear warmup + cosine decay
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    # ---- 训练循环 ----
    global_step = 0
    best_loss = float('inf')
    history = {'steps': [], 'loss': [], 'mlm_acc': [], 'lr': []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_tokens = 0
        accum_loss = 0.0

        data_iter = iter(dataloader)
        step_in_epoch = 0

        while step_in_epoch < args.steps_per_epoch:
            try:
                input_ids, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                input_ids, labels = next(data_iter)

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            logits = raw_model(input_ids) if isinstance(model, DDP) else model(input_ids)
            # logits: [B, L, V], labels: [B, L]
            loss = loss_fn(logits.reshape(-1, vocab_size), labels.reshape(-1))
            loss = loss / args.grad_accum
            loss.backward()

            # MLM accuracy
            pred = logits.argmax(-1)
            mask = labels != -100
            correct = (pred[mask] == labels[mask]).sum().item()
            n_tokens = mask.sum().item()

            epoch_correct += correct
            epoch_tokens += n_tokens
            accum_loss += loss.item() * args.grad_accum

            step_in_epoch += 1

            if (step_in_epoch + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.log_interval == 0 and is_main:
                    avg_loss = accum_loss / args.log_interval
                    mlm_acc = epoch_correct / max(epoch_tokens, 1) * 100
                    lr = scheduler.get_last_lr()[0]
                    history['steps'].append(global_step)
                    history['loss'].append(avg_loss)
                    history['mlm_acc'].append(mlm_acc)
                    history['lr'].append(lr)
                    print(f'  Step {global_step}: loss={avg_loss:.4f}, '
                          f'mlm_acc={mlm_acc:.2f}%, lr={lr:.2e}')
                    accum_loss = 0.0
                    epoch_correct = 0
                    epoch_tokens = 0

                # 保存 checkpoint
                if global_step % args.eval_interval == 0 and is_main:
                    ckpt_dir = os.path.join(args.save_dir, f'step_{global_step}')
                    os.makedirs(ckpt_dir, exist_ok=True)
                    state = raw_model.state_dict() if isinstance(model, DDP) \
                        else model.state_dict()
                    torch.save({'model_state': state, 'step': global_step,
                                'config': vars(args), 'history': history},
                               os.path.join(ckpt_dir, 'checkpoint.pt'))
                    print(f'  Checkpoint saved to {ckpt_dir}')

    # ---- 最终保存 ----
    if is_main:
        os.makedirs(args.save_dir, exist_ok=True)
        final_path = os.path.join(args.save_dir, 'final_model.pt')
        state = raw_model.state_dict() if isinstance(model, DDP) else model.state_dict()
        torch.save({'model_state': state, 'step': global_step,
                    'config': vars(args), 'history': history}, final_path)
        print(f'Final model saved to {final_path}')

        # 保存训练历史
        with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    cleanup_ddp()


if __name__ == '__main__':
    main()
