#!/usr/bin/env python3
"""纵深验证脚本：长度扩展 + 噪声鲁棒性

实验1：长度扩展（50, 100, 200, 500）
实验2：噪声鲁棒性（noise_std=0.1）
"""

import json
import os
import subprocess
import sys


CONFIGS = {
    'length': {
        'seq_lens': [50, 100, 200, 500],
        'noise_std': 0.0,
        'num_epochs': 100,
        'num_train': 10000,
        'num_val': 2000,
        'batch_size': 128,
    },
    'noise': {
        'seq_lens': [50, 100],
        'noise_std': 0.1,
        'num_epochs': 100,
        'num_train': 10000,
        'num_val': 2000,
        'batch_size': 128,
    }
}

MODELS = ['rrn', 'lstm']


def run(task, model, seq_len, num_epochs, num_train, num_val, batch_size, noise_std, device):
    """运行单个实验"""
    name = f"adding_{model}_len{seq_len}_noise{noise_std}"
    output = f"{name}.json"

    cmd = [
        sys.executable, 'train.py',
        '--task', 'adding',
        '--model', model,
        '--seq_len', str(seq_len),
        '--num_epochs', str(num_epochs),
        '--num_train', str(num_train),
        '--num_val', str(num_val),
        '--batch_size', str(batch_size),
        '--noise_std', str(noise_std),
        '--device', device,
        '--silent',
        '--output', output,
    ]

    print(f"\n[RUN] {name}")
    print(f"      {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        print(f"[ERROR] {name} failed!")
        return None

    # 读取结果
    with open(output, 'r') as f:
        res = json.load(f)
    print(f"[DONE] {name} -> Params={res['num_params']:,} ValMSE={res['final_val_mse']:.6f} Time={res['train_time_sec']:.1f}s")
    return res


def main():
    device = 'cuda' if os.system("python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null | grep True >/dev/null") == 0 else 'cpu'
    print(f"Using device: {device}")

    results = {}

    # =====================================================================
    # 实验1：长度扩展
    # =====================================================================
    print("\n" + "=" * 70)
    print("实验1：长度扩展 (Adding Problem)")
    print("=" * 70)

    cfg = CONFIGS['length']
    for seq_len in cfg['seq_lens']:
        for model in MODELS:
            res = run(
                'adding', model, seq_len,
                cfg['num_epochs'], cfg['num_train'], cfg['num_val'],
                cfg['batch_size'], cfg['noise_std'], device
            )
            if res:
                results[f"len{seq_len}_{model}"] = res

    # =====================================================================
    # 实验2：噪声鲁棒性
    # =====================================================================
    print("\n" + "=" * 70)
    print("实验2：噪声鲁棒性 (noise_std=0.1)")
    print("=" * 70)

    cfg = CONFIGS['noise']
    for seq_len in cfg['seq_lens']:
        for model in MODELS:
            res = run(
                'adding', model, seq_len,
                cfg['num_epochs'], cfg['num_train'], cfg['num_val'],
                cfg['batch_size'], cfg['noise_std'], device
            )
            if res:
                results[f"len{seq_len}_noise{model}"] = res

    # =====================================================================
    # 汇总报告
    # =====================================================================
    print("\n" + "=" * 70)
    print("汇总报告")
    print("=" * 70)

    print("\n【实验1：长度扩展】验证 MSE（越低越好）")
    print(f"{'SeqLen':>8} | {'RRN Params':>12} | {'RRN MSE':>12} | {'LSTM Params':>12} | {'LSTM MSE':>12}")
    print("-" * 70)
    for seq_len in CONFIGS['length']['seq_lens']:
        rrn_key = f"len{seq_len}_rrn"
        lstm_key = f"len{seq_len}_lstm"
        rrn_p = results.get(rrn_key, {}).get('num_params', 'N/A')
        rrn_m = results.get(rrn_key, {}).get('final_val_mse', None)
        lstm_p = results.get(lstm_key, {}).get('num_params', 'N/A')
        lstm_m = results.get(lstm_key, {}).get('final_val_mse', None)

        rrn_m_str = f"{rrn_m:.6f}" if rrn_m is not None else "N/A"
        lstm_m_str = f"{lstm_m:.6f}" if lstm_m is not None else "N/A"
        rrn_p_str = f"{rrn_p:,}" if isinstance(rrn_p, int) else "N/A"
        lstm_p_str = f"{lstm_p:,}" if isinstance(lstm_p, int) else "N/A"

        print(f"{seq_len:>8} | {rrn_p_str:>12} | {rrn_m_str:>12} | {lstm_p_str:>12} | {lstm_m_str:>12}")

    print("\n【实验2：噪声鲁棒性】(noise_std=0.1) 验证 MSE")
    print(f"{'SeqLen':>8} | {'RRN MSE':>12} | {'LSTM MSE':>12} | {'RRN 退化':>12} | {'LSTM 退化':>12}")
    print("-" * 70)
    for seq_len in CONFIGS['noise']['seq_lens']:
        clean_rrn = results.get(f"len{seq_len}_rrn", {}).get('final_val_mse', None)
        noise_rrn = results.get(f"len{seq_len}_noise_rrn", {}).get('final_val_mse', None)
        clean_lstm = results.get(f"len{seq_len}_lstm", {}).get('final_val_mse', None)
        noise_lstm = results.get(f"len{seq_len}_noise_lstm", {}).get('final_val_mse', None)

        rrn_deg = (noise_rrn - clean_rrn) if clean_rrn and noise_rrn else None
        lstm_deg = (noise_lstm - clean_lstm) if clean_lstm and noise_lstm else None

        rrn_str = f"{noise_rrn:.6f}" if noise_rrn is not None else "N/A"
        lstm_str = f"{noise_lstm:.6f}" if noise_lstm is not None else "N/A"
        rrn_deg_str = f"{rrn_deg:+.6f}" if rrn_deg is not None else "N/A"
        lstm_deg_str = f"{lstm_deg:+.6f}" if lstm_deg is not None else "N/A"

        print(f"{seq_len:>8} | {rrn_str:>12} | {lstm_str:>12} | {rrn_deg_str:>12} | {lstm_deg_str:>12}")

    # 保存汇总
    with open('deep_experiments_summary.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n汇总结果已保存到 deep_experiments_summary.json")


if __name__ == '__main__':
    main()
