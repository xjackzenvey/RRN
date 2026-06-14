#!/usr/bin/env python3
"""
Experiment C: Omega Visualization & Gradient Analysis

Analyzes trained RRN models to understand:
  1. What does a trained omega vector look like?
  2. Does resonance preserve gradient flow at long distances?
  3. How do attention weights evolve across bounces?

Outputs: ASCII histograms and statistics (no external plotting dependencies).
"""

import math
import json
import sys
import torch
import torch.nn as nn

sys.path.insert(0, '.')
from models import RRN, RRNNoResonance
from tasks import AddingProblemDataset


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_model(ModelClass, model_name, seq_len, epochs=100, lr=1e-3):
    """Train a model on Adding Problem and return the trained model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)

    ds_train = AddingProblemDataset(10000, seq_len, seed=42)
    ds_val = AddingProblemDataset(1000, seq_len, seed=43)
    loader_train = torch.utils.data.DataLoader(ds_train, batch_size=128, shuffle=True)
    loader_val = torch.utils.data.DataLoader(ds_val, batch_size=128)

    model = ModelClass(2, 32, 8, 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_loss = float('inf')
    best_state = None
    history = {'train_loss': [], 'val_mse': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x, y in loader_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x).squeeze(), y)
            loss.backward()
            opt.step()
            train_loss += loss.item()
        train_loss /= len(loader_train)

        model.eval()
        val_mse = 0
        with torch.no_grad():
            for x, y in loader_val:
                x, y = x.to(device), y.to(device)
                pred = model(x).squeeze()
                val_mse += ((pred - y) ** 2).sum().item()
        val_mse /= len(ds_val)

        history['train_loss'].append(train_loss)
        history['val_mse'].append(val_mse)

        if train_loss < best_loss:
            best_loss = train_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 20 == 0:
            print(f"  {model_name} epoch {epoch+1:3d}: loss={train_loss:.4f} val_mse={val_mse:.6f}")

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def analyze_omega(model, name):
    """Extract and analyze omega values."""
    omega = model.omega.detach().cpu()
    omega_clamped = torch.tanh(omega) * math.pi

    print(f"\n{'='*60}")
    print(f"Omega Analysis: {name}")
    print(f"{'='*60}")

    # Statistics
    print(f"\n  Raw omega:      min={omega.min():.4f}, max={omega.max():.4f}, "
          f"mean={omega.mean():.4f}, std={omega.std():.4f}")
    print(f"  Clamped (tanh*pi): min={omega_clamped.min():.4f}, max={omega_clamped.max():.4f}, "
          f"mean={omega_clamped.mean():.4f}, std={omega_clamped.std():.4f}")

    # Frequency distribution
    abs_clamped = omega_clamped.abs()
    bins = [(0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, math.pi)]
    print(f"\n  Frequency distribution (|tanh(omega)*pi|, {len(omega)} dims):")
    for lo, hi in bins:
        count = ((abs_clamped >= lo) & (abs_clamped < hi)).sum().item()
        bar = '#' * (count * 50 // len(omega))
        print(f"    [{lo:5.1f}, {hi:5.1f}): {count:3d} {bar}")

    # Sorted values
    sorted_vals = omega_clamped.sort().values
    print(f"\n  Sorted clamped omega (first 10, last 10):")
    print(f"    smallest: {sorted_vals[:10].tolist()}")
    print(f"    largest:  {sorted_vals[-10:].tolist()}")

    return omega, omega_clamped


def analyze_gradients(model_rrn, model_nores, seq_len=500):
    """Compare gradient norms across sequence positions for RRN vs noRes."""
    device = next(model_rrn.parameters()).device

    # Create a sample with known target positions
    torch.manual_seed(123)
    batch_size = 4
    u = torch.rand(batch_size, seq_len, device=device)
    mask = torch.zeros(batch_size, seq_len, device=device)
    # Put the two masks at positions 10 and seq_len-10 (far apart)
    mask[:, 10] = 1.0
    mask[:, seq_len - 10] = 1.0
    x = torch.stack([u, mask], dim=-1)
    y = (u * mask).sum(dim=1)

    print(f"\n{'='*60}")
    print(f"Gradient Analysis: RRN vs NoRes (seq_len={seq_len})")
    print(f"{'='*60}")
    print(f"  Mask positions: 10 and {seq_len-10}")
    print(f"  Target values: {y.tolist()}")

    for name, model in [('RRN', model_rrn), ('RRN-noRes', model_nores)]:
        model.train()
        model.zero_grad()
        pred = model(x).squeeze()
        loss = ((pred - y) ** 2).mean()
        loss.backward()

        # Collect gradient norms per parameter group
        grad_norms = {}
        for pname, param in model.named_parameters():
            if param.grad is not None:
                grad_norms[pname] = param.grad.norm().item()

        print(f"\n  {name} gradient norms:")
        for pname, gnorm in sorted(grad_norms.items()):
            print(f"    {pname:25s}: {gnorm:.6f}")

        # Total gradient
        total_grad = sum(v**2 for v in grad_norms.values()) ** 0.5
        print(f"    {'total':25s}: {total_grad:.6f}")


def analyze_attention(model_rrn, seq_len=500):
    """Extract attention weights from each bounce to see evolution."""
    device = next(model_rrn.parameters()).device

    torch.manual_seed(123)
    u = torch.rand(1, seq_len, device=device)
    mask = torch.zeros(1, seq_len, device=device)
    mask[:, 10] = 1.0
    mask[:, seq_len - 10] = 1.0
    x = torch.stack([u, mask], dim=-1)

    # Manual forward pass capturing attention
    model_rrn.eval()
    with torch.no_grad():
        B = 1
        K = model_rrn.W_k(x)
        V = model_rrn.W_v(x)
        h = torch.zeros(B, model_rrn.state_dim, device=device)

        attn_history = []
        for t in range(1, model_rrn.num_bounces + 1):
            attn_scores = torch.bmm(K, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(model_rrn.state_dim)
            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_history.append(attn_weights[0].cpu())  # [seq_len]

            context = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)
            omega_clamped = torch.tanh(model_rrn.omega) * math.pi
            cos_term = torch.cos(omega_clamped * t)
            sin_term = torch.sin(omega_clamped * t)
            h_new = h * cos_term + context * sin_term
            h_new = model_rrn.norm(h_new + model_rrn.mlp(h_new))
            h = h_new

    print(f"\n{'='*60}")
    print(f"Attention Evolution Across Bounces (seq_len={seq_len})")
    print(f"{'='*60}")
    print(f"  Mask positions: 10 (value={u[0,10]:.4f}) and {seq_len-10} (value={u[0,seq_len-10]:.4f})")
    print()

    for t, attn in enumerate(attn_history):
        attn_at_pos1 = attn[10].item()
        attn_at_pos2 = attn[seq_len - 10].item()
        # Top 5 attended positions
        top5 = attn.topk(5)
        top5_str = ", ".join(f"pos{idx}({w:.3f})" for w, idx in zip(top5.values, top5.indices))
        entropy = -(attn * (attn + 1e-10).log()).sum().item()
        print(f"  Bounce {t+1}: pos10={attn_at_pos1:.4f}, pos{seq_len-10}={attn_at_pos2:.4f}, "
              f"entropy={entropy:.2f}, top5=[{top5_str}]")


def main():
    print("Experiment C: Omega Visualization & Gradient Analysis")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print()

    # ------------------------------------------------------------------
    # Part 1: Train models and analyze omega
    # ------------------------------------------------------------------
    print("Part 1: Training RRN and RRN-noRes on Adding len=500")
    print("-" * 60)

    model_rrn, hist_rrn = train_one_model(RRN, 'RRN', seq_len=500)
    omega_raw, omega_clamped = analyze_omega(model_rrn, 'RRN (trained on len=500)')

    model_nores, hist_nores = train_one_model(RRNNoResonance, 'RRN-noRes', seq_len=500)

    # Also train on len=50 for comparison
    print("\nPart 1b: Training RRN on Adding len=50 (short sequence)")
    print("-" * 60)
    model_rrn_short, _ = train_one_model(RRN, 'RRN-short', seq_len=50)
    omega_short_raw, omega_short_clamped = analyze_omega(model_rrn_short, 'RRN (trained on len=50)')

    # ------------------------------------------------------------------
    # Part 2: Compare gradient norms
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Part 2: Gradient Flow Comparison")
    print(f"{'='*60}")
    analyze_gradients(model_rrn, model_nores, seq_len=500)

    # ------------------------------------------------------------------
    # Part 3: Attention evolution
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Part 3: Attention Weight Evolution")
    print(f"{'='*60}")
    analyze_attention(model_rrn, seq_len=500)
    analyze_attention(model_rrn_short, seq_len=50)

    # ------------------------------------------------------------------
    # Part 4: Model convergence comparison
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Part 4: Training Convergence")
    print(f"{'='*60}")
    print(f"\n  RRN (len=500):")
    print(f"    Final train loss: {hist_rrn['train_loss'][-1]:.6f}")
    print(f"    Final val MSE:    {hist_rrn['val_mse'][-1]:.8f}")
    print(f"    Best val MSE:     {min(hist_rrn['val_mse']):.8f} (epoch {hist_rrn['val_mse'].index(min(hist_rrn['val_mse']))+1})")

    print(f"\n  RRN-noRes (len=500):")
    print(f"    Final train loss: {hist_nores['train_loss'][-1]:.6f}")
    print(f"    Final val MSE:    {hist_nores['val_mse'][-1]:.8f}")
    print(f"    Best val MSE:     {min(hist_nores['val_mse']):.8f} (epoch {hist_nores['val_mse'].index(min(hist_nores['val_mse']))+1})")

    # Convergence gap
    rrn_best = min(hist_rrn['val_mse'])
    nores_best = min(hist_nores['val_mse'])
    print(f"\n  Resonant advantage at convergence: {nores_best/rrn_best:.1f}x")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Experiment C Summary")
    print(f"{'='*60}")
    print(f"""
  1. Omega distribution (len=500):
     - Range: [{omega_clamped.min():.3f}, {omega_clamped.max():.3f}]
     - Std: {omega_clamped.std():.3f}
     - Low-freq dims (<0.1): {(omega_clamped.abs()<0.1).sum().item()}/{omega_clamped.shape[0]}
     - High-freq dims (>1.0): {(omega_clamped.abs()>1.0).sum().item()}/{omega_clamped.shape[0]}

  2. Omega distribution (len=50):
     - Range: [{omega_short_clamped.min():.3f}, {omega_short_clamped.max():.3f}]
     - Std: {omega_short_clamped.std():.3f}

  3. RRN resonant advantage: {nores_best/rrn_best:.1f}x better MSE
""")

    print("Experiment C complete!")


if __name__ == '__main__':
    main()
