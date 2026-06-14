"""
BPE tokenizer 训练和加载，用于 RRN MLM 预训练。

Phase 1: 在 5% OpenWebText 上训练 BPE（vocab_size=30K），
         字符覆盖率 > 99.9%。
"""

import os
import argparse
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders


def train_tokenizer(data_files, vocab_size=30000, min_frequency=2, output_path="tokenizer.json"):
    """在大规模文本文件上训练 BPE tokenizer"""
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # 特殊 token
    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        show_progress=True,
    )

    tokenizer.train(files=data_files, trainer=trainer)
    tokenizer.save(output_path)
    return tokenizer


def load_tokenizer(path="tokenizer.json"):
    return Tokenizer.from_file(path)


def load_tokenizer_fast(path="tokenizer.json"):
    """加载为 HuggingFace fast tokenizer（用于 batch encoding）"""
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_file=path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/home/yrx/workspace/OpenWebText/plain_text")
    parser.add_argument("--num_files", type=int, default=4,
                        help="Phase 1: 使用前 N 个 Parquet 文件训练 tokenizer")
    parser.add_argument("--vocab_size", type=int, default=30000)
    parser.add_argument("--output", default="tokenizer.json")
    args = parser.parse_args()

    # 将 Parquet 文件导出为文本文件供 tokenizer 训练
    import tempfile
    import pandas as pd

    temp_dir = tempfile.mkdtemp()
    txt_files = []

    parquet_files = sorted(
        [f for f in os.listdir(args.data_dir) if f.endswith('.parquet')]
    )[:args.num_files]

    print(f"Exporting {len(parquet_files)} Parquet files to text for tokenizer training...")
    total_chars = 0
    for pf in parquet_files:
        df = pd.read_parquet(os.path.join(args.data_dir, pf))
        txt_path = os.path.join(temp_dir, pf.replace('.parquet', '.txt'))
        with open(txt_path, 'w', encoding='utf-8') as f:
            for text in df['text']:
                f.write(text + '\n')
                total_chars += len(text)
        txt_files.append(txt_path)

    print(f"Total chars: {total_chars:,}")
    print(f"Training BPE tokenizer with vocab_size={args.vocab_size}...")

    tokenizer = train_tokenizer(txt_files, vocab_size=args.vocab_size,
                                output_path=args.output)

    # Cleanup
    import shutil
    shutil.rmtree(temp_dir)

    print(f"Tokenizer saved to {args.output}")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")
