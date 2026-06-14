import json, glob
for f in sorted(glob.glob("DNALongBench/val_*.json")):
    data = json.load(open(f))
    model = data["model"]
    hist = data["history"]["val"]
    best = max(hist, key=lambda x: x["f1"])
    print(f"{model:12s} | Params: {str(data.get('params', 'N/A')):>10} | Best F1: {best['f1']:.4f} | Acc: {best['acc']:.4f} | AUC: {best['auc']:.4f}")
