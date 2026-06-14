#!/usr/bin/env python3
"""
信用卡欺诈检测批量实验脚本
"""

import json
import os
import subprocess
import sys


EXPERIMENTS = [
    {
        'name': 'rrn_small',
        'model': 'rrn',
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 15,
    },
    {
        'name': 'rrn_no_res_small',
        'model': 'rrn_no_res',
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 15,
    },
    {
        'name': 'rnn_small',
        'model': 'rnn',
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 15,
    },
    {
        'name': 'lstm_small',
        'model': 'lstm',
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 1,
        'num_epochs': 15,
    },
    {
        'name': 'transformer_small',
        'model': 'transformer',
        'state_dim': 64,
        'num_bounces': 8,
        'num_layers': 2,
        'num_epochs': 15,
    },
    {
        'name': 'rrn_medium',
        'model': 'rrn',
        'state_dim': 128,
        'num_bounces': 12,
        'num_layers': 1,
        'num_epochs': 15,
    },
    {
        'name': 'transformer_medium',
        'model': 'transformer',
        'state_dim': 128,
        'num_bounces': 12,
        'num_layers': 2,
        'num_epochs': 15,
    },
]


def run_exp(exp_config):
    name = exp_config['name']
    output = f"results_{name}.json"

    cmd = [
        sys.executable, 'train.py',
        '--model', exp_config['model'],
        '--state_dim', str(exp_config['state_dim']),
        '--num_bounces', str(exp_config['num_bounces']),
        '--num_layers', str(exp_config['num_layers']),
        '--num_epochs', str(exp_config['num_epochs']),
        '--use_class_weights',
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
    print("信用卡欺诈检测实验")
    print("=" * 70)

    for exp in EXPERIMENTS:
        name = exp['name']
        res = run_exp(exp)
        results[name] = res
        if res:
            print(f"[DONE] {name}: TestF1={res['test_f1']:.4f} "
                  f"AUC={res['test_auc']:.4f} Recall={res['test_fraud_recall']:.4f} "
                  f"Params={res['num_params']:,}")

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)

    print("\n【小规模对比】")
    print(f"{'Exp':>20} | {'Model':>12} | {'Params':>10} | {'TestF1':>8} | {'AUC':>8} | {'Recall':>8}")
    print("-" * 75)
    for name in ['rrn_small', 'rrn_no_res_small', 'rnn_small', 'lstm_small', 'transformer_small']:
        if name in results and results[name]:
            r = results[name]
            print(f"{name:>20} | {r['model']:>12} | {r['num_params']:>10,} | {r['test_f1']:>8.4f} | {r['test_auc']:>8.4f} | {r['test_fraud_recall']:>8.4f}")

    print("\n【中规模对比】")
    print(f"{'Exp':>20} | {'Model':>12} | {'Params':>10} | {'TestF1':>8} | {'AUC':>8} | {'Recall':>8}")
    print("-" * 75)
    for name in ['rrn_medium', 'transformer_medium']:
        if name in results and results[name]:
            r = results[name]
            print(f"{name:>20} | {r['model']:>12} | {r['num_params']:>10,} | {r['test_f1']:>8.4f} | {r['test_auc']:>8.4f} | {r['test_fraud_recall']:>8.4f}")

    with open('ccfd_summary.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
