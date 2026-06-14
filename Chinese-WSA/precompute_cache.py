"""
预计算 BERT hidden states 缓存。

因为 BERT 完全冻结，所有 pair 的 BERT 表示可以一次性算好、存盘。
训练时直接读缓存，速度提升 ~50x。
"""

import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertModel
from tqdm import tqdm

from dataset_bert import (
    load_all_data, build_sense_dict, BERTGlossPairDataset, BERTGlossInferenceDataset,
)


@torch.no_grad()
def cache_pair_dataset(dataset, bert_model, device, save_path, batch_size=128):
    """预计算 pair 数据集的 BERT hidden states 并保存"""
    bert_model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    all_hidden = []
    all_mask = []
    all_labels = []

    for batch in tqdm(loader, desc=f'Caching -> {os.path.basename(save_path)}'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch['token_type_ids'].to(device)
        labels = batch['label']

        out = bert_model(input_ids=input_ids, attention_mask=attention_mask,
                         token_type_ids=token_type_ids)
        hidden = out.last_hidden_state.cpu().half()  # fp16 省一半空间
        mask = attention_mask.cpu().bool()

        all_hidden.append(hidden)
        all_mask.append(mask)
        all_labels.append(labels)

    # 拼接并保存
    all_hidden = torch.cat(all_hidden, dim=0)
    all_mask = torch.cat(all_mask, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    torch.save({'hidden': all_hidden, 'mask': all_mask, 'labels': all_labels}, save_path)
    print(f'  Saved: {all_hidden.shape}, {all_hidden.element_size() * all_hidden.numel() / 1e9:.1f} GB')


@torch.no_grad()
def cache_inference_dataset(dataset, bert_model, device, save_path, batch_size=128):
    """预计算推理数据集的 BERT hidden states 并保存。

    每个 sample 是 [n_candidates, max_len] 的 token ids，
    保存为 [n_candidates, max_len, 768] hidden states。
    """
    bert_model.eval()
    all_samples = []

    for sample in tqdm(dataset, desc=f'Caching -> {os.path.basename(save_path)}'):
        input_ids = sample['input_ids']          # [n_cand, max_len]
        attention_mask = sample['attention_mask']
        token_type_ids = sample['token_type_ids']

        # 分批过 BERT
        n_cand = len(input_ids)
        hidden_list = []
        for i in range(0, n_cand, batch_size):
            end = min(i + batch_size, n_cand)
            out = bert_model(
                input_ids=input_ids[i:end].to(device),
                attention_mask=attention_mask[i:end].to(device),
                token_type_ids=token_type_ids[i:end].to(device),
            )
            hidden_list.append(out.last_hidden_state.cpu().half())

        all_hidden = torch.cat(hidden_list, dim=0) if len(hidden_list) > 1 else hidden_list[0]

        all_samples.append({
            'hidden': all_hidden,                                   # [n_cand, max_len, 768] fp16
            'mask': attention_mask.bool(),                          # [n_cand, max_len]
            'gold_senses': sample['gold_senses'],
            'candidates': sample['candidates'],
            'target': sample['target'],
        })

    torch.save(all_samples, save_path)
    print(f'  Saved: {len(all_samples)} instances')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bert_model', default='google-bert/bert-base-chinese')
    parser.add_argument('--max_len', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained(args.bert_model)
    bert = BertModel.from_pretrained(args.bert_model).to(device)
    bert.eval()

    out_dir = os.path.dirname(os.path.abspath(__file__))

    # ---- 加载数据 ----
    train_data, val_data, test_data = load_all_data()
    sense_dict = build_sense_dict([train_data, val_data, test_data])

    # ---- 训练集 pair 缓存 ----
    print('\n=== Caching train pairs ===')
    train_pair_ds = BERTGlossPairDataset(train_data, sense_dict, tokenizer, max_len=args.max_len)
    cache_pair_dataset(train_pair_ds, bert, device,
                       os.path.join(out_dir, 'cache_train_pairs.pt'),
                       batch_size=args.batch_size)

    # ---- 验证集 inference 缓存 ----
    print('\n=== Caching val inference ===')
    val_inf_ds = BERTGlossInferenceDataset(val_data, sense_dict, tokenizer, max_len=args.max_len)
    cache_inference_dataset(val_inf_ds, bert, device,
                            os.path.join(out_dir, 'cache_val_inference.pt'),
                            batch_size=args.batch_size)

    # ---- 测试集 inference 缓存 ----
    print('\n=== Caching test inference ===')
    test_inf_ds = BERTGlossInferenceDataset(test_data, sense_dict, tokenizer, max_len=args.max_len)
    cache_inference_dataset(test_inf_ds, bert, device,
                            os.path.join(out_dir, 'cache_test_inference.pt'),
                            batch_size=args.batch_size)

    # ---- Sense dict ----
    torch.save(sense_dict, os.path.join(out_dir, 'cache_sense_dict.pt'))

    print('\nAll caches saved.')


if __name__ == '__main__':
    main()
