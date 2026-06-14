import argparse
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models import (
    RRN, RRNNoResonance, RRNGeoInit, RRNMultiBand, RRNMultiBandNoRes,
    SimpleRNN, SimpleLSTM, FastMamba, FastRWKV4,
    CopyTaskModel, AddingProblemModel,
)
from tasks import CopyTaskDataset, AddingProblemDataset, AccumulationDataset


def count_parameters(model):
    """统计可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, loader, criterion, optimizer, task_type, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(x)

        if task_type == 'copy':
            # output: [batch, seq_len, vocab_size]
            # y: [batch, seq_len]
            loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
        else:
            # output: [batch, 1] or [batch]
            # y: [batch]
            loss = criterion(output.squeeze(), y)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, task_type, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_mse = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        output = model(x)

        if task_type == 'copy':
            loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
            pred = output.argmax(dim=-1)  # [batch, seq_len]
            # 完全正确率：整行全部预测正确才算对
            correct_rows = (pred == y).all(dim=-1).sum().item()
            total_correct += correct_rows
            total_samples += y.size(0)
        else:
            pred = output.squeeze()
            loss = criterion(pred, y)
            # 回归任务用 MSE 和相对误差评估
            mse = nn.functional.mse_loss(pred, y, reduction='sum').item()
            total_mse += mse
            total_samples += y.size(0)

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    if task_type == 'copy':
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        return avg_loss, accuracy, None
    else:
        avg_mse = total_mse / total_samples if total_samples > 0 else 0.0
        return avg_loss, None, avg_mse


def build_model(args, task_type):
    """根据参数构建模型"""
    if task_type == 'copy':
        output_dim = args.seq_len * args.vocab_size
        if args.model == 'rrn':
            encoder = RRN(args.embed_dim, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_geoinit':
            encoder = RRNGeoInit(args.embed_dim, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_no_res':
            encoder = RRNNoResonance(args.embed_dim, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_multiband':
            encoder = RRNMultiBand(args.embed_dim, args.state_dim, args.num_bounces,
                                   output_dim, args.num_bands, args.dropout)
        elif args.model == 'rrn_multiband_nores':
            encoder = RRNMultiBandNoRes(args.embed_dim, args.state_dim, args.num_bounces,
                                        output_dim, args.num_bands, args.dropout)
        elif args.model == 'rnn':
            encoder = SimpleRNN(args.embed_dim, args.hidden_dim, output_dim, args.num_layers, args.dropout)
        elif args.model == 'mamba':
            encoder = FastMamba(args.embed_dim, args.hidden_dim, args.vocab_size,
                                num_layers=args.num_layers, dropout=args.dropout,
                                per_position=True)
        else:  # lstm
            encoder = SimpleLSTM(args.embed_dim, args.hidden_dim, output_dim, args.num_layers, args.dropout)
        model = CopyTaskModel(encoder, args.vocab_size, args.embed_dim, args.seq_len)

    elif task_type == 'adding':
        output_dim = 1
        if args.model == 'rrn':
            encoder = RRN(2, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_geoinit':
            encoder = RRNGeoInit(2, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_no_res':
            encoder = RRNNoResonance(2, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_multiband':
            encoder = RRNMultiBand(2, args.state_dim, args.num_bounces,
                                   output_dim, args.num_bands, args.dropout)
        elif args.model == 'rrn_multiband_nores':
            encoder = RRNMultiBandNoRes(2, args.state_dim, args.num_bounces,
                                        output_dim, args.num_bands, args.dropout)
        elif args.model == 'rnn':
            encoder = SimpleRNN(2, args.hidden_dim, output_dim, args.num_layers, args.dropout)
        elif args.model == 'mamba':
            encoder = FastMamba(2, args.hidden_dim, output_dim,
                                num_layers=args.num_layers, dropout=args.dropout)
        elif args.model == 'rwkv4':
            encoder = FastRWKV4(2, args.hidden_dim, output_dim,
                                num_layers=args.num_layers, dropout=args.dropout)
        else:  # lstm
            encoder = SimpleLSTM(2, args.hidden_dim, output_dim, args.num_layers, args.dropout)
        model = AddingProblemModel(encoder)

    else:  # accumulation
        output_dim = 1
        if args.model == 'rrn':
            encoder = RRN(1, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_no_res':
            encoder = RRNNoResonance(1, args.state_dim, args.num_bounces, output_dim, args.dropout)
        elif args.model == 'rrn_multiband':
            encoder = RRNMultiBand(1, args.state_dim, args.num_bounces,
                                   output_dim, args.num_bands, args.dropout)
        elif args.model == 'rrn_multiband_nores':
            encoder = RRNMultiBandNoRes(1, args.state_dim, args.num_bounces,
                                        output_dim, args.num_bands, args.dropout)
        elif args.model == 'rnn':
            encoder = SimpleRNN(1, args.hidden_dim, output_dim, args.num_layers, args.dropout)
        elif args.model == 'mamba':
            encoder = FastMamba(1, args.hidden_dim, output_dim,
                                num_layers=args.num_layers, dropout=args.dropout)
        elif args.model == 'rwkv4':
            encoder = FastRWKV4(1, args.hidden_dim, output_dim,
                                num_layers=args.num_layers, dropout=args.dropout)
        else:  # lstm
            encoder = SimpleLSTM(1, args.hidden_dim, output_dim, args.num_layers, args.dropout)
        model = AddingProblemModel(encoder)

    return model


def main():
    parser = argparse.ArgumentParser(description='RRN 玩具实验训练脚本')

    # 任务与模型
    parser.add_argument('--task', type=str, default='copy', choices=['copy', 'adding', 'accumulation'])
    parser.add_argument('--model', type=str, default='rrn',
                        choices=['rrn', 'rrn_no_res', 'rrn_geoinit',
                                 'rnn', 'lstm', 'mamba',
                                 'rrn_multiband', 'rrn_multiband_nores',
                                 'rwkv4'])

    # 数据
    parser.add_argument('--seq_len', type=int, default=10)
    parser.add_argument('--vocab_size', type=int, default=10)
    parser.add_argument('--num_train', type=int, default=10000)
    parser.add_argument('--num_val', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=64)

    # 模型结构
    parser.add_argument('--embed_dim', type=int, default=16)
    parser.add_argument('--state_dim', type=int, default=32,
                        help='RRN 状态向量维度')
    parser.add_argument('--hidden_dim', type=int, default=32,
                        help='RNN/LSTM 隐藏层维度')
    parser.add_argument('--num_bounces', type=int, default=8,
                        help='RRN 反弹次数')
    parser.add_argument('--num_bands', type=int, default=4,
                        help='RRNMultiBand 频带数')
    parser.add_argument('--num_layers', type=int, default=1,
                        help='RNN/LSTM 层数')
    parser.add_argument('--dropout', type=float, default=0.1)

    # 训练
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--noise_std', type=float, default=0.0,
                        help='加法任务输入噪声标准差（仅 adding 有效）')
    parser.add_argument('--normalize', action='store_true',
                        help='accumulation任务：输出归一化（除以序列长度）')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    # 输出
    parser.add_argument('--output', type=str, default='results.json')
    parser.add_argument('--silent', action='store_true',
                        help='不打印 epoch 日志（用于批量跑实验）')

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    # ------------------------------------------------------------------
    # 数据
    # ------------------------------------------------------------------
    if args.task == 'copy':
        train_ds = CopyTaskDataset(args.num_train, args.seq_len, args.vocab_size, seed=args.seed)
        val_ds = CopyTaskDataset(args.num_val, args.seq_len, args.vocab_size, seed=args.seed + 1)
    elif args.task == 'adding':
        train_ds = AddingProblemDataset(args.num_train, args.seq_len, noise_std=args.noise_std, seed=args.seed)
        val_ds = AddingProblemDataset(args.num_val, args.seq_len, noise_std=args.noise_std, seed=args.seed + 1)
    else:  # accumulation
        train_ds = AccumulationDataset(args.num_train, args.seq_len, normalize=args.normalize, seed=args.seed)
        val_ds = AccumulationDataset(args.num_val, args.seq_len, normalize=args.normalize, seed=args.seed + 1)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # ------------------------------------------------------------------
    # 模型
    # ------------------------------------------------------------------
    model = build_model(args, args.task)
    model = model.to(args.device)
    num_params = count_parameters(model)

    if not args.silent:
        print(f"Task: {args.task} | Model: {args.model} | SeqLen: {args.seq_len}")
        print(f"Parameters: {num_params:,}")
        print("-" * 60)

    # ------------------------------------------------------------------
    # 损失函数 & 优化器
    # ------------------------------------------------------------------
    if args.task == 'copy':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # ------------------------------------------------------------------
    # 训练循环
    # ------------------------------------------------------------------
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],   # copy 任务用
        'val_mse': [],   # adding 任务用
    }

    best_metric = float('inf')  # 对于 copy 是最低 loss，对于 adding 也是最低 loss
    start_time = time.time()

    for epoch in range(args.num_epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, args.task, args.device)
        val_loss, val_acc, val_mse = evaluate(model, val_loader, criterion, args.task, args.device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc if val_acc is not None else 0.0)
        history['val_mse'].append(val_mse if val_mse is not None else 0.0)

        if not args.silent and (epoch + 1) % 10 == 0:
            if args.task == 'copy':
                print(f"Epoch {epoch+1:3d}/{args.num_epochs}: "
                      f"TrainLoss={train_loss:.4f} ValLoss={val_loss:.4f} ValAcc={val_acc:.4f}")
            else:
                print(f"Epoch {epoch+1:3d}/{args.num_epochs}: "
                      f"TrainLoss={train_loss:.4f} ValLoss={val_loss:.4f} ValMSE={val_mse:.6f}")

        # 保存最佳模型（基于 val_loss）
        if val_loss < best_metric:
            best_metric = val_loss

    elapsed = time.time() - start_time

    # ------------------------------------------------------------------
    # 最终结果
    # ------------------------------------------------------------------
    final_train_loss = history['train_loss'][-1]
    final_val_loss = history['val_loss'][-1]
    final_val_acc = history['val_acc'][-1]
    final_val_mse = history['val_mse'][-1]

    if not args.silent:
        print("-" * 60)
        if args.task == 'copy':
            print(f"Final -> TrainLoss={final_train_loss:.4f} "
                  f"ValLoss={final_val_loss:.4f} ValAcc={final_val_acc:.4f}")
        else:
            print(f"Final -> TrainLoss={final_train_loss:.4f} "
                  f"ValLoss={final_val_loss:.4f} ValMSE={final_val_mse:.6f}")
        print(f"Training time: {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # 保存结果
    # ------------------------------------------------------------------
    result = {
        'task': args.task,
        'model': args.model,
        'seq_len': args.seq_len,
        'vocab_size': args.vocab_size,
        'num_params': num_params,
        'num_epochs': args.num_epochs,
        'train_time_sec': elapsed,
        'final_train_loss': final_train_loss,
        'final_val_loss': final_val_loss,
        'final_val_acc': final_val_acc,
        'final_val_mse': final_val_mse,
        'history': history,
        'config': vars(args),
    }

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    if not args.silent:
        print(f"Results saved to {args.output}")


if __name__ == '__main__':
    main()
