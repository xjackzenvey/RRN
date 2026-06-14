#!/usr/bin/env python3
"""
实验 A：多频带谐振 vs 无谐振消融

核心假设：
  多频带 RRN（谐振）> 多频带 RRN（无谐振）在长程记忆任务上，
  因为谐振的频率分离机制在长距离信息保持上有架构性优势。

对比组：
  1. RRNMultiBand (谐振) vs RRNMultiBandNoRes (可学习标量混合) — 核心对比
  2. 原始 RRN vs RRNNoResonance — 对照（已跑过的实验）
  3. 频带消融：MultiBand 1/2/4/8 频带在 Adding len=500 上的表现

任务：
  - Adding Problem (len=50, 100, 200, 500)
  - Accumulation (len=50, 100, norm=True)
  - IMDB (需要手动在 imdb/ 目录跑)

用法：
  python experiment_a.py
"""

import json
import os
import subprocess
import sys
from collections import defaultdict

# 固定使用 GPU 5
os.environ['CUDA_VISIBLE_DEVICES'] = '5'
ENV = {**os.environ, 'CUDA_VISIBLE_DEVICES': '5'}

# ---------------------------------------------------------------------------
# 实验配置
# ---------------------------------------------------------------------------

ADDING_SEQ_LENS = [50, 100, 200, 500]
ACCUM_SEQ_LENS = [50, 100]
BAND_ABLATION = [1, 2, 4, 8]  # Adding len=500

# 所有需要跑的模型
TOY_MODELS = [
    'rrn', 'rrn_no_res',           # 原始 RRN 对照
    'rrn_multiband', 'rrn_multiband_nores',  # 多频带核心对比
]

# IMDB 模型
IMDB_MODELS = [
    'rrn', 'rrn_no_res',
    'rrn_multiband', 'rrn_multiband_nores',
]

# 通用参数
COMMON_ARGS = {
    'num_train': 10000,
    'num_val': 1000,
    'batch_size': 128,
    'num_epochs': 100,
    'lr': 1e-3,
    'state_dim': 32,
    'hidden_dim': 32,
    'num_bounces': 8,
    'num_layers': 1,
    'dropout': 0.1,
    'seed': 42,
}


def run_toy_experiment(task, model, seq_len, extra_args=None):
    """运行单个玩具实验，若已有结果则跳过"""
    output_file = f"exp_a_{task}_{model}_len{seq_len}.json"

    # 跳过已完成的实验
    if os.path.exists(output_file):
        try:
            with open(output_file) as f:
                r = json.load(f)
            mse = r.get('final_val_mse', 'N/A')
            print(f"  [{task}/{model}/len={seq_len}] SKIP (already done, MSE={mse:.6f})", flush=True)
            return r
        except Exception:
            pass

    cmd = [
        sys.executable, 'train.py',
        '--task', task,
        '--model', model,
        '--seq_len', str(seq_len),
        '--output', output_file,
        '--silent',
    ]
    for k, v in COMMON_ARGS.items():
        cmd.extend([f'--{k}', str(v)])
    if extra_args:
        for k, v in extra_args.items():
            if v is None or v == '':
                cmd.append(f'--{k}')  # flag, no value
            else:
                cmd.extend([f'--{k}', str(v)])

    label = f"{task}/{model}/len={seq_len}"
    print(f"  [{label}] running...", end=' ', flush=True)
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1200, env=ENV)
        if os.path.exists(output_file):
            with open(output_file) as f:
                r = json.load(f)
            print(f"ok (MSE={r.get('final_val_mse', 'N/A'):.6f})", flush=True)
            return r
        else:
            print("FAIL (no output)", flush=True)
            return None
    except subprocess.TimeoutExpired:
        print("TIMEOUT", flush=True)
        return None
    except subprocess.CalledProcessError as e:
        last_line = e.stderr.strip().split('\n')[-1] if e.stderr else 'unknown'
        print(f"FAIL: {last_line[-120:]}", flush=True)
        return None


def run_imdb_experiment(model):
    """运行 IMDB 实验（在 imdb/ 目录下）"""
    output_file = f"../toys/exp_a_imdb_{model}.json"
    imdb_dir = os.path.join(os.path.dirname(__file__), '..', 'imdb')

    cmd = [
        sys.executable, 'train.py',
        '--model', model,
        '--embed_dim', '64',
        '--state_dim', '64',
        '--num_bounces', '8',
        '--num_layers', '1',
        '--num_epochs', '20',
        '--lr', '2e-4',
        '--batch_size', '64',
        '--dropout', '0.3',
        '--output', output_file,
    ]

    label = f"imdb/{model}"
    print(f"  [{label}] running...", end=' ', flush=True)
    try:
        result = subprocess.run(
            cmd, check=True, capture_output=True, text=True,
            timeout=3600, cwd=imdb_dir, env=ENV
        )
        if os.path.exists(os.path.join(imdb_dir, output_file)):
            return True
        # try relative to imdb dir
        actual = os.path.join(imdb_dir, f"exp_a_imdb_{model}.json")
        if os.path.exists(actual):
            return True
        print("FAIL (no output file)")
        return False
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return False
    except subprocess.CalledProcessError as e:
        print(f"FAIL")
        return False


def print_separator(char='=', width=90):
    print(char * width)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("=" * 90)
    print("实验 A：多频带谐振 (MultiBand) vs 无谐振 (MultiBandNoRes)")
    print("=" * 90)
    print()

    # =========================================================================
    # Phase 1: Adding Problem
    # =========================================================================
    print("【Phase 1】Adding Problem — 长程记忆测试")
    print_separator('-')

    adding_results = defaultdict(dict)
    for seq_len in ADDING_SEQ_LENS:
        for model in TOY_MODELS:
            r = run_toy_experiment('adding', model, seq_len)
            if r:
                adding_results[seq_len][model] = r['final_val_mse']

    print()

    # =========================================================================
    # Phase 2: Accumulation (normalized)
    # =========================================================================
    print("【Phase 2】Accumulation (归一化) — 数值累加精度测试")
    print_separator('-')

    accum_results = defaultdict(dict)
    for seq_len in ACCUM_SEQ_LENS:
        for model in TOY_MODELS:
            r = run_toy_experiment('accumulation', model, seq_len,
                                   extra_args={'normalize': None})
            if r:
                accum_results[seq_len][model] = r['final_val_mse']

    print()

    # =========================================================================
    # Phase 3: Band Ablation
    # =========================================================================
    print("【Phase 3】频带消融 — Adding len=500, MultiBand 1/2/4/8 bands")
    print_separator('-')

    band_ablation_results = {}
    for n_bands in BAND_ABLATION:
        state_dim = 32
        if state_dim % n_bands != 0:
            state_dim = (state_dim // n_bands) * n_bands
        # 为每个频带数使用唯一的输出文件名
        label = f"adding/rrn_multiband_bands{n_bands}/len=500"
        output_file = f"exp_a_adding_rrn_multiband_bands{n_bands}_len500.json"

        # 跳过已完成的实验
        if os.path.exists(output_file):
            with open(output_file) as f:
                r = json.load(f)
            print(f"  [{label}] SKIP (already done, MSE={r.get('final_val_mse', 'N/A'):.6f})", flush=True)
            band_ablation_results[n_bands] = r['final_val_mse']
            continue

        cmd = [
            sys.executable, 'train.py',
            '--task', 'adding',
            '--model', 'rrn_multiband',
            '--seq_len', '500',
            '--output', output_file,
            '--silent',
        ]
        for k, v in COMMON_ARGS.items():
            cmd.extend([f'--{k}', str(v)])
        cmd.extend(['--num_bands', str(n_bands)])
        cmd.extend(['--state_dim', str(state_dim)])

        print(f"  [{label}] running...", end=' ', flush=True)
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1200, env=ENV)
            if os.path.exists(output_file):
                with open(output_file) as f:
                    r = json.load(f)
                print(f"ok (MSE={r.get('final_val_mse', 'N/A'):.6f})", flush=True)
                band_ablation_results[n_bands] = r['final_val_mse']
            else:
                print("FAIL", flush=True)
                band_ablation_results[n_bands] = None
        except Exception as e:
            print(f"FAIL: {e}", flush=True)
            band_ablation_results[n_bands] = None
        if r:
            band_ablation_results[n_bands] = r['final_val_mse']

    print()

    # =========================================================================
    # Phase 4: IMDB
    # =========================================================================
    print("【Phase 4】IMDB 情感分类")
    print_separator('-')

    imdb_results = {}
    for model in IMDB_MODELS:
        ok = run_imdb_experiment(model)
        imdb_results[model] = ok  # 稍后从文件读取

    # 尝试读取 IMDB 结果
    imdb_acc = {}
    for model in IMDB_MODELS:
        paths = [
            f"exp_a_imdb_{model}.json",
            f"../imdb/exp_a_imdb_{model}.json",
        ]
        for p in paths:
            if os.path.exists(p):
                with open(p) as f:
                    r = json.load(f)
                imdb_acc[model] = r.get('test_acc', r.get('best_val_acc', None))
                break

    print()

    # =========================================================================
    # 汇总报告
    # =========================================================================
    print()
    print("=" * 90)
    print("汇总结果")
    print("=" * 90)
    print()

    # ---- Adding Problem 汇总 ----
    print("【Adding Problem】验证 MSE (越低越好)")
    header = f"{'SeqLen':>8}"
    for m in TOY_MODELS:
        header += f" | {m:>20}"
    print(header)
    print_separator('-', 90)

    for seq_len in ADDING_SEQ_LENS:
        row = f"{seq_len:>8}"
        best_mse = float('inf')
        best_model = None
        for m in TOY_MODELS:
            mse = adding_results[seq_len].get(m, None)
            if mse is not None:
                row += f" | {mse:>20.8f}"
                if mse < best_mse:
                    best_mse = mse
                    best_model = m
            else:
                row += f" | {'N/A':>20}"
        # Highlight winner
        row += f" | best: {best_model}"
        print(row)

    print()
    print("关键对比 — 多频带谐振 vs 无谐振:")
    for seq_len in ADDING_SEQ_LENS:
        mb = adding_results[seq_len].get('rrn_multiband')
        mb_no = adding_results[seq_len].get('rrn_multiband_nores')
        orig = adding_results[seq_len].get('rrn')
        orig_no = adding_results[seq_len].get('rrn_no_res')
        if mb is not None and mb_no is not None:
            ratio = mb_no / mb if mb > 0 else float('inf')
            print(f"  len={seq_len:>3}: MultiBand {mb:.8f} vs NoRes {mb_no:.8f} "
                  f"(谐振优势 {ratio:.1f}x)  |  "
                  f"Original RRN {orig:.8f} vs NoRes {orig_no:.8f} "
                  f"({orig_no/orig:.1f}x)" if orig and orig_no else "")

    # ---- Accumulation 汇总 ----
    print()
    print("【Accumulation (归一化)】验证 MSE (越低越好)")
    header = f"{'SeqLen':>8}"
    for m in TOY_MODELS:
        header += f" | {m:>20}"
    print(header)
    print_separator('-', 90)

    for seq_len in ACCUM_SEQ_LENS:
        row = f"{seq_len:>8}"
        best_mse = float('inf')
        best_model = None
        for m in TOY_MODELS:
            mse = accum_results[seq_len].get(m, None)
            if mse is not None:
                row += f" | {mse:>20.8f}"
                if mse < best_mse:
                    best_mse = mse
                    best_model = m
            else:
                row += f" | {'N/A':>20}"
        row += f" | best: {best_model}"
        print(row)

    # ---- Band Ablation 汇总 ----
    print()
    print("【频带消融】Adding len=500, RRNMultiBand (越低越好)")
    print(f"{'#Bands':>8} | {'MSE':>12}")
    print_separator('-', 25)
    for n_bands in BAND_ABLATION:
        mse = band_ablation_results.get(n_bands, None)
        if mse is not None:
            print(f"{n_bands:>8} | {mse:>12.8f}")
        else:
            print(f"{n_bands:>8} | {'N/A':>12}")

    # ---- IMDB 汇总 ----
    print()
    print("【IMDB 情感分类】Test Accuracy (越高越好)")
    print(f"{'Model':>25} | {'Test Acc':>10}")
    print_separator('-', 40)
    for model in IMDB_MODELS:
        acc = imdb_acc.get(model, None)
        if acc is not None:
            print(f"{model:>25} | {acc:>10.4f}")
        else:
            print(f"{model:>25} | {'N/A':>10}")

    # =========================================================================
    # 关键结论
    # =========================================================================
    print()
    print("=" * 90)
    print("【关键结论】")
    print("=" * 90)
    print()

    # 1. MultiBand 谐振 vs 无谐振
    print("1. 多频带谐振是否优于多频带无谐振？")
    for seq_len in ADDING_SEQ_LENS:
        mb = adding_results[seq_len].get('rrn_multiband')
        mb_no = adding_results[seq_len].get('rrn_multiband_nores')
        if mb is not None and mb_no is not None:
            if mb < mb_no:
                ratio = mb_no / mb
                print(f"   len={seq_len}: ✅ MultiBand 谐振优 {ratio:.1f}x")
            else:
                ratio = mb / mb_no
                print(f"   len={seq_len}: ❌ MultiBand 无谐振优 {ratio:.1f}x")

    # 2. 频带数量是否影响性能
    print()
    print("2. 频带数量对长序列性能的影响 (Adding len=500)")
    if len(band_ablation_results) >= 2:
        bands_sorted = sorted(band_ablation_results.items())
        for n_bands, mse in bands_sorted:
            print(f"   {n_bands} bands: MSE={mse:.8f}")
        if bands_sorted[0][1] < bands_sorted[-1][1]:
            print(f"   → 频带越多，性能越好 (从 {bands_sorted[0][0]} 到 {bands_sorted[-1][0]} bands)")
        else:
            print(f"   → 频带数量增加未带来收益，可能已饱和")

    print()
    print("=" * 90)
    print("实验 A 完成！")
    print("=" * 90)


if __name__ == '__main__':
    main()
