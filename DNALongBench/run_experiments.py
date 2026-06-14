"""
DNALongBench 批量对比脚本
"""

import os
import subprocess
import json

MODELS = [
    {"name": "rrn",       "args": ["--model", "rrn",       "--state_dim", "64", "--num_bounces", "8"]},
    {"name": "rrn_nores", "args": ["--model", "rrn_nores", "--state_dim", "64", "--num_bounces", "8"]},
    {"name": "rnn",       "args": ["--model", "rnn",       "--state_dim", "64", "--num_layers", "1"]},
    {"name": "lstm",      "args": ["--model", "lstm",      "--state_dim", "64", "--num_layers", "1"]},
    {"name": "transformer","args": ["--model", "transformer","--state_dim", "64", "--num_layers", "2", "--batch_size", "8"]},
]

COMMON_ARGS = [
    "--data_dir", "datasets/dnalongbench/enhancer_target_gene",
    "--output_dir", "DNALongBench",
    "--embed_dim", "64",
    "--dropout", "0.2",
    "--max_len", "8192",
    "--lr", "1e-3",
    "--epochs", "20",
    "--batch_size", "16",
    "--seed", "42",
]


def run_experiment(model_config):
    cmd = ["python", "DNALongBench/train.py"] + COMMON_ARGS + model_config["args"]
    print(f"\n{'='*60}")
    print(f"Running {model_config['name']}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    subprocess.run(cmd, check=True)


def summarize_results():
    print("\n" + "="*60)
    print("Summary of Results")
    print("="*60)
    results = []
    for m in MODELS:
        path = f"DNALongBench/val_{m['name']}.json"
        if os.path.exists(path):
            with open(path, "r") as f:
                data = json.load(f)
            hist = data["history"]["val"]
            best = max(hist, key=lambda x: x["f1"])
            params = data.get("params", "N/A")
            results.append({
                "model": m["name"],
                "best_f1": best["f1"],
                "acc": best["acc"],
                "recall": best["recall"],
                "precision": best["precision"],
                "auc": best["auc"],
                "params": params,
            })
            print(f"{m['name']:12s} | Params: {str(params):>10s} | F1: {best['f1']:.4f} | Acc: {best['acc']:.4f} | Recall: {best['recall']:.4f} | AUC: {best['auc']:.4f}")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="all", help="comma-separated model names or 'all'")
    args = parser.parse_args()

    if args.models != "all":
        names = set(args.models.split(","))
        MODELS = [m for m in MODELS if m["name"] in names]

    for m in MODELS:
        run_experiment(m)

    summarize_results()
