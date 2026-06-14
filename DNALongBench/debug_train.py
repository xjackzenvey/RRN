import sys, torch, torch.nn as nn
sys.path.insert(0, "DNALongBench")
from dataset import EnhancerTargetDataset
from models import build_encoder, DNAClassifier

# Load a tiny subset
ds = EnhancerTargetDataset(
    tsv_path="datasets/dnalongbench/enhancer_target_gene/targets/CRISPRi_EPI_K562_hg19.data.tsv",
    fasta_path="datasets/dnalongbench/enhancer_target_gene/seqs/hg19.fa",
    max_len=2048,
)
train_ds, val_ds = ds.get_train_val()

# Take first 32 samples
from torch.utils.data import Subset, DataLoader
train_small = Subset(train_ds, range(32))
loader = DataLoader(train_small, batch_size=8, shuffle=True)

model = DNAClassifier(
    build_encoder("rrn", 64, 128, 8, 1, 0.2),
    vocab_size=5, embed_dim=64, dropout=0.2
).cuda()

criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([18.0]).cuda())
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        probs = torch.sigmoid(logits)
        print(f"epoch={epoch} loss={loss.item():.4f} y={y.cpu().numpy()} probs={probs.detach().cpu().numpy().round(3)}")
        break
    # Check on same batch after update
    with torch.no_grad():
        for x, y in loader:
            x = x.cuda()
            logits = model(x)
            probs = torch.sigmoid(logits)
            print(f"  After epoch {epoch}: probs={probs.cpu().numpy().round(3)}")
            break
