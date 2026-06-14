import sys, os, time
sys.path.insert(0, "DNALongBench")
from dataset import EnhancerTargetDataset

start = time.time()
ds = EnhancerTargetDataset(
    tsv_path="datasets/dnalongbench/enhancer_target_gene/targets/CRISPRi_EPI_K562_hg19.data.tsv",
    fasta_path="datasets/dnalongbench/enhancer_target_gene/seqs/hg19.fa",
    max_len=8192,
)
print(f"Dataset loaded in {time.time()-start:.1f}s")
print(f"Total samples: {len(ds)}")
train_ds, val_ds = ds.get_train_val()
print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
print(f"Class weights: {ds.get_class_weights().numpy()}")
x, y = ds[0]
print(f"First sample shape: {x.shape}, label: {y.item()}")
print(f"First 50 tokens: {x[:50].tolist()}")
