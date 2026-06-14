#!/usr/bin/env python3
"""批量运行对比实验

用法：
    python run_experiments.py

这个脚本会自动运行所有配置的实验，包括：
1. 复制任务 (seq_len = 5, 10, 20)
2. 加法任务 (seq_len = 10, 50, 100)
3. 消融实验：RRN vs RRN(无谐振) vs RNN vs LSTM

最后输出汇总表格。
"""

import json
import os
import subprocess
import sys
from collections import defaultdict


# ---------------------------------------------------------------------------
# 实验配置
# ---------------------------------------------------------------------------

COPY_SEQ_LENS = [5, 10, 20]
ADDING_SEQ_LENS = [10, 50, 100]

# 模型列表
MODELS = ['rrn', 'rrn_no_res', 'rnn', 'lstm', 'mamba', 'rwkv4']

# 通用超参数（可根据需要调整）
COMMON_ARGS = {
    'num_train': 10000,
    'num_val': 1000,
    'batch_size': 64,
    'num_epochs': 100,
    'lr': 1e-3,
    'embed_dim': 16,
    'state_dim': 32,
    'hidden_dim': 32,
    'num_bounces': 8,
    'num_layers': 1,
    'dropout': 0.1,
    'seed': 42,
}


def run_single_experiment(task, model, seq_len, extra_args=None):
    """运行单个实验，返回结果文件路径"""
    output_file = f"results_{task}_{model}_len{seq_len}.json"

    cmd = [
        sys.executable, 'train.py',
        '--task', task,
        '--model', model,
        '--seq_len', str(seq_len),
        '--output', output_file,
        '--silent',  # 批量运行时减少输出
    ]

    # 添加通用参数
    for k, v in COMMON_ARGS.items():
        cmd.extend([f'--{k}', str(v)])

    # 添加额外参数
    if extra_args:
        for k, v in extra_args.items():
            cmd.extend([f'--{k}', str(v)])

    print(f"[RUN] {' '.join(cmd[:6])} ... -> {output_file}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {output_file} failed!")
        print(e.stderr)
        return None

    return output_file


def load_result(filepath):
    if filepath is None or not os.path.exists(filepath):
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def print_separator(char='=', length=80):
    print(char * length)


def main():
    print("=" * 80)
    print("RRN 玩具实验批量运行脚本")
    print("=" * 80)
    print()

    all_results = defaultdict(list)

    # =====================================================================
    # 1. 复制任务
    # =====================================================================
    print("【复制任务 Copy Task】")
    print_separator('-')
    for seq_len in COPY_SEQ_LENS:
        for model in MODELS:
            outfile = run_single_experiment('copy', model, seq_len,
                                            extra_args={'vocab_size': 10})
            res = load_result(outfile)
            if res:
                all_results[('copy', seq_len)].append(res)
    print()

    # =====================================================================
    # 2. 加法任务
    # =====================================================================
    print("【加法任务 Adding Problem】")
    print_separator('-')
    for seq_len in ADDING_SEQ_LENS:
        for model in MODELS:
            outfile = run_single_experiment('adding', model, seq_len)
            res = load_result(outfile)
            if res:
                all_results[('adding', seq_len)].append(res)
    print()

    # =====================================================================
    # 3. 汇总报告
    # =====================================================================
    print("=" * 80)
    print("汇总结果")
    print("=" * 80)
    print()

    # ---- 复制任务 ----
    print("【复制任务】完全正确率 (Val Acc)")
    print(f"{'SeqLen':>8} | {'RRN':>10} | {'RRN-noRes':>10} | {'RNN':>10} | {'LSTM':>10} | {'Mamba':>10} | {'最佳':>10}")
    print_separator('-', 80)
    for seq_len in COPY_SEQ_LENS:
        results = {r['model']: r for r in all_results[('copy', seq_len)]}
        row = f"{seq_len:>8}"
        best_model = None
        best_acc = -1.0
        for m in MODELS:
            if m in results:
                acc = results[m]['final_val_acc']
                row += f" | {acc:>10.4f}"
                if acc > best_acc:
                    best_acc = acc
                    best_model = m
            else:
                row += f" | {'N/A':>10}"
        row += f" | {best_model:>10}"
        print(row)
    print()

    # ---- 加法任务 ----
    print("【加法任务】验证 MSE (越低越好)")
    print(f"{'SeqLen':>8} | {'RRN':>10} | {'RRN-noRes':>10} | {'RNN':>10} | {'LSTM':>10} | {'Mamba':>10} | {'最佳':>10}")
    print_separator('-', 80)
    for seq_len in ADDING_SEQ_LENS:
        results = {r['model']: r for r in all_results[('adding', seq_len)]}
        row = f"{seq_len:>8}"
        best_model = None
        best_mse = float('inf')
        for m in MODELS:
            if m in results:
                mse = results[m]['final_val_mse']
                row += f" | {mse:>10.6f}"
                if mse < best_mse:
                    best_mse = mse
                    best_model = m
            else:
                row += f" | {'N/A':>10}"
        row += f" | {best_model:>10}"
        print(row)
    print()

    # ---- 参数量对比 ----
    print("【参数量对比】")
    print(f"{'Task':>10} | {'SeqLen':>8} | {'RRN':>10} | {'RRN-noRes':>10} | {'RNN':>10} | {'LSTM':>10} | {'Mamba':>10}")
    print_separator('-', 80)
    for task, seq_len in list(all_results.keys()):
        results = {r['model']: r for r in all_results[(task, seq_len)]}
        row = f"{task:>10} | {seq_len:>8}"
        for m in MODELS:
            if m in results:
                params = results[m]['num_params']
                row += f" | {params:>10,}"
            else:
                row += f" | {'N/A':>10}"
        print(row)
    print()

    # ---- 消融实验关键结论 ----
    print("=" * 80)
    print("【关键结论】")
    print("=" * 80)

    # 检查 RRN vs RRN-noRes
    print("\n1. 谐振机制是否有效？ (RRN vs RRN-noRes)")
    for task, seq_len in list(all_results.keys()):
        results = {r['model']: r for r in all_results[(task, seq_len)]}
        if 'rrn' in results and 'rrn_no_res' in results:
            if task == 'copy':
                diff = results['rrn']['final_val_acc'] - results['rrn_no_res']['final_val_acc']
                metric = f"Acc 提升 {diff:+.4f}"
            else:
                diff = results['rrn_no_res']['final_val_mse'] - results['rrn']['final_val_mse']
                metric = f"MSE 降低 {diff:+.6f}"
            print(f"   {task:>5} len={seq_len:>3}: {metric}")

    print("\n2. 长序列性能衰减 (Adding Problem)")
    rnn_mse_10 = None
    rnn_mse_100 = None
    for seq_len in ADDING_SEQ_LENS:
        results = {r['model']: r for r in all_results[('adding', seq_len)]}
        if 'rnn' in results:
            if seq_len == 10:
                rnn_mse_10 = results['rnn']['final_val_mse']
            elif seq_len == 100:
                rnn_mse_100 = results['rnn']['final_val_mse']
    if rnn_mse_10 and rnn_mse_100:
        print(f"   RNN:  MSE 从 {rnn_mse_10:.6f} (len=10) -> {rnn_mse_100:.6f} (len=100)")

    rrn_mse_10 = None
    rrn_mse_100 = None
    for seq_len in ADDING_SEQ_LENS:
        results = {r['model']: r for r in all_results[('adding', seq_len)]}
        if 'rrn' in results:
            if seq_len == 10:
                rrn_mse_10 = results['rrn']['final_val_mse']
            elif seq_len == 100:
                rrn_mse_100 = results['rrn']['final_val_mse']
    if rrn_mse_10 and rrn_mse_100:
        print(f"   RRN:  MSE 从 {rrn_mse_10:.6f} (len=10) -> {rrn_mse_100:.6f} (len=100)")

    print("\n" + "=" * 80)
    print("实验完成！详细结果保存在 results_*.json 文件中。")
    print("=" * 80)


if __name__ == '__main__':
    main()
