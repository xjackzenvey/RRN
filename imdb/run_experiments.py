#!/usr/bin/env python3
"""
IMDB 批量实验脚本

运行 RRN、RRN-noRes、RNN、LSTM 在 IMDB 上的对比实验。
"""

import json
import os
import subprocess
import sys


EXPERIMENTS = [
    {
        'name': 'rrn_small',
        'model': 'rrn',
        'embed_dim': 64,
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 20,
    },
    {
        'name': 'lstm_small',
        'model': 'lstm',
        'embed_dim': 64,
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 20,
    },
    {
        'name': 'rnn_small',
        'model': 'rnn',
        'embed_dim': 64,
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 20,
    },
    {
        'name': 'rrn_no_res_small',
        'model': 'rrn_no_res',
        'embed_dim': 64,
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 20,
    },
    {
        'name': 'rrn_medium',
        'model': 'rrn',
        'embed_dim': 128,
        'state_dim': 128,
        'num_bounces': 12,
        'num_layers': 1,
        'num_epochs': 20,
    },
    {
        'name': 'lstm_medium',
        'model': 'lstm',
        'embed_dim': 128,
        'state_dim': 256,
        'num_bounces': 12,
        'num_layers': 2,
        'num_epochs': 20,
    },
    {
        'name': 'rnn_medium',
        'model': 'rnn',
        'embed_dim': 128,
        'state_dim': 256,
        'num_bounces': 12,
        'num_layers': 2,
        'num_epochs': 20,
    },
    {
        'name': 'rrn_no_res_medium',
        'model': 'rrn_no_res',
        'embed_dim': 128,
        'state_dim': 128,
        'num_bounces': 12,
        'num_layers': 1,
        'num_epochs': 20,
    },
    # RWKV-4 baseline
    {
        'name': 'rwkv4_small',
        'model': 'rwkv4',
        'embed_dim': 64,
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 20,
    },
    {
        'name': 'rwkv4_medium',
        'model': 'rwkv4',
        'embed_dim': 128,
        'state_dim': 128,
        'num_bounces': 12,
        'num_layers': 1,
        'num_epochs': 20,
    },
]


def run_exp(exp_config):
    name = exp_config['name']
    output = f"results_{name}.json"

    cmd = [
        sys.executable, 'train.py',
        '--model', exp_config['model'],
        '--embed_dim', str(exp_config['embed_dim']),
        '--state_dim', str(exp_config['state_dim']),
        '--num_bounces', str(exp_config['num_bounces']),
        '--num_layers', str(exp_config['num_layers']),
        '--num_epochs', str(exp_config['num_epochs']),
        '--output', output,
        '--silent',
    ]

    print(f"\n[RUN] {name}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {name} failed!")
        print(e.stderr)
        return None

    with open(output, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    results = {}

    print("=" * 70)
    print("IMDB 情感分类实验")
    print("=" * 70)

    for exp in EXPERIMENTS:
        name = exp['name']
        res = run_exp(exp)
        results[name] = res
        if res:
            print(f"[DONE] {name}: TestAcc={res['test_acc']:.4f} "
                  f"Params={res['num_params']:,} Time={res['train_time_sec']:.1f}s")

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)

    print("\n【小规模对比】")
    print(f"{'Exp':>20} | {'Model':>10} | {'Params':>10} | {'TestAcc':>10} | {'Time(s)':>10}")
    print("-" * 70)
    for name in ['rrn_small', 'rrn_no_res_small', 'rnn_small', 'lstm_small', 'rwkv4_small']:
        if name in results and results[name]:
            r = results[name]
            print(f"{name:>20} | {r['model']:>10} | {r['num_params']:>10,} | {r['test_acc']:>10.4f} | {r['train_time_sec']:>10.1f}")

    print("\n【中规模对比】")
    print(f"{'Exp':>20} | {'Model':>10} | {'Params':>10} | {'TestAcc':>10} | {'Time(s)':>10}")
    print("-" * 70)
    for name in ['rrn_medium', 'rrn_no_res_medium', 'rnn_medium', 'lstm_medium']:
        if name in results and results[name]:
            r = results[name]
            print(f"{name:>20} | {r['model']:>10} | {r['num_params']:>10,} | {r['test_acc']:>10.4f} | {r['train_time_sec']:>10.1f}")

    with open('imdb_summary.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
