#!/usr/bin/env python3
"""
Experiment B: Geometric Frequency Initialization

Compares three models on Adding Problem:
  - RRN (random omega init ~ N(0, 0.05))
  - RRNGeoInit (geometric spacing: omega[i] = base * 2^(i/step) * sign * pi)
  - RRN-noRes (no resonance, baseline)

Hypothesis: geometric initialization provides better frequency coverage from
the start, improving long-range memory performance over random init.
"""

import json
import os
import subprocess
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = '5'
ENV = {**os.environ, 'CUDA_VISIBLE_DEVICES': '5'}

SEQ_LENS = [50, 100, 200, 500]
MODELS = ['rrn', 'rrn_geoinit', 'rrn_no_res']
MODEL_NAMES = {'rrn': 'RRN', 'rrn_geoinit': 'GeoInit', 'rrn_no_res': 'NoRes'}

COMMON_ARGS = {
    'num_train': 10000, 'num_val': 1000, 'batch_size': 128,
    'num_epochs': 100, 'lr': 1e-3,
    'state_dim': 32, 'hidden_dim': 32, 'num_bounces': 8,
    'num_layers': 1, 'dropout': 0.1, 'seed': 42,
}


def run(task, model, seq_len):
    output_file = f"exp_b_{task}_{model}_len{seq_len}.json"
    if os.path.exists(output_file):
        with open(output_file) as f:
            r = json.load(f)
        mse = r.get('final_val_mse', '?')
        print(f"  [{task}/{MODEL_NAMES[model]}/len={seq_len}] SKIP (MSE={mse:.8f})", flush=True)
        return r

    cmd = [sys.executable, 'train.py', '--task', task, '--model', model,
           '--seq_len', str(seq_len), '--output', output_file, '--silent']
    for k, v in COMMON_ARGS.items():
        cmd.extend([f'--{k}', str(v)])

    label = f"{task}/{MODEL_NAMES[model]}/len={seq_len}"
    print(f"  [{label}] running...", end=' ', flush=True)
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       timeout=1200, env=ENV)
        if os.path.exists(output_file):
            with open(output_file) as f:
                r = json.load(f)
            mse = r.get('final_val_mse', '?')
            t = r.get('train_time_sec', 0)
            print(f"ok (MSE={mse:.8f}, {t:.0f}s)", flush=True)
            return r
        print("FAIL", flush=True)
    except subprocess.TimeoutExpired:
        print("TIMEOUT", flush=True)
    except subprocess.CalledProcessError as e:
        print(f"FAIL", flush=True)
    return None


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print("=" * 80)
    print("Experiment B: Geometric Frequency Initialization")
    print("=" * 80)
    print()

    results = {}

    print("Adding Problem")
    print("-" * 80)
    for seq_len in SEQ_LENS:
        for model in MODELS:
            r = run('adding', model, seq_len)
            if r:
                results[(seq_len, model)] = r['final_val_mse']
    print()

    # Summary
    print("=" * 80)
    print("Results: Adding Problem MSE (lower is better)")
    print("=" * 80)
    header = f"{'SeqLen':>8}"
    for m in MODELS:
        header += f" | {MODEL_NAMES[m]:>12}"
    print(header)
    print("-" * 80)

    for seq_len in SEQ_LENS:
        row = f"{seq_len:>8}"
        best_mse, best_name = float('inf'), ''
        for model in MODELS:
            mse = results.get((seq_len, model))
            if mse is not None:
                row += f" | {mse:>12.8f}"
                if mse < best_mse:
                    best_mse, best_name = mse, model
            else:
                row += f" | {'?':>12}"
        row += f" | best: {MODEL_NAMES.get(best_name, '?')}"
        print(row)

    print()
    print("Key Comparisons:")
    for seq_len in SEQ_LENS:
        rrn = results.get((seq_len, 'rrn'))
        geo = results.get((seq_len, 'rrn_geoinit'))
        nores = results.get((seq_len, 'rrn_no_res'))
        if rrn and geo and nores:
            geo_vs_rrn = rrn / geo if geo > 0 else 0
            geo_vs_nores = nores / geo if geo > 0 else 0
            print(f"  len={seq_len:>3}: GeoInit vs RRN = {geo_vs_rrn:.1f}x, "
                  f"GeoInit vs NoRes = {geo_vs_nores:.1f}x")
            if geo < rrn:
                print(f"           GeoInit BETTER than RRN by {rrn/geo:.1f}x")
            else:
                print(f"           RRN better than GeoInit by {geo/rrn:.1f}x")

    print()
    print("=" * 80)
    print("Experiment B complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
