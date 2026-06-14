"""
Phase 1: 预计算 BERT [CLS] 嵌入作为蒸馏 teacher 信号

对训练集所有 60K 句子-释义对，用 BERT（冻结）提取 [CLS] token 表示，
保存为 .pt 文件供蒸馏训练使用。
"""

import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer
from tqdm import tqdm

from dataset_bert import load_all_data, build_sense_dict, BERTGlossPairDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bert_model', default='google-bert/bert-base-chinese')
    parser.add_argument('--max_len', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--output', default='bert_teacher_embeddings.pt')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 加载数据（仅训练集）
    train_data, val_data, test_data = load_all_data()
    sense_dict = build_sense_dict([train_data, val_data, test_data])

    # BERT tokenizer + dataset
    tokenizer = BertTokenizer.from_pretrained(args.bert_model)
    dataset = BERTGlossPairDataset(train_data, sense_dict, tokenizer,
                                    max_len=args.max_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    print(f'Total training pairs: {len(dataset)}')

    # BERT 模型（冻结）
    from transformers import BertModel
    bert = BertModel.from_pretrained(args.bert_model).to(device)
    bert.eval()
    for p in bert.parameters():
        p.requires_grad = False

    # 预计算所有 [CLS] embeddings
    all_cls = []
    all_labels = []
    all_input_ids = []  # 保留用于后续可能需要的分析
    all_masks = []

    print('Extracting BERT [CLS] embeddings...')
    with torch.no_grad():
        for batch in tqdm(loader, desc='BERT encode'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label']

            out = bert(input_ids=input_ids, attention_mask=attention_mask)
            cls_emb = out.last_hidden_state[:, 0, :]  # [batch, 768]

            all_cls.append(cls_emb.cpu().half())  # fp16 节省空间
            all_labels.append(labels)

    # 拼接并保存
    teacher_embeddings = torch.cat(all_cls, dim=0)  # [N, 768] fp16
    teacher_labels = torch.cat(all_labels, dim=0)    # [N]

    out_path = os.path.join(os.path.dirname(__file__), args.output)
    torch.save({
        'embeddings': teacher_embeddings,  # [N, 768] fp16
        'labels': teacher_labels,           # [N] float
        'num_pairs': len(dataset),
    }, out_path)

    print(f'Saved to {out_path}')
    print(f'Shape: {teacher_embeddings.shape}, Labels: {teacher_labels.shape}')
    print(f'Disk size: {os.path.getsize(out_path) / (1024**2):.1f} MB')


if __name__ == '__main__':
    main()
