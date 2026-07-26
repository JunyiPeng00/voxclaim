from __future__ import annotations
import sys
import numpy as np
import torch

CKPT = "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner/third_party/w2vbert_sv/mhfa_W2VB_ft_v5/models/avg_model.pt"

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ckpt
for key in ("model", "state_dict", "module"):
    if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
        sd = sd[key]
        break
print("top-level type:", type(ckpt).__name__, "| state_dict entries:", len(sd))

# 1) dump candidate layer-weight tensors: 1-D (or squeezable) of plausible #layers
print("\n=== candidate layer-weight params (1-D, len 12..60, or name hints) ===")
cands = {}
for k, v in sd.items():
    if not torch.is_tensor(v):
        continue
    sh = tuple(v.shape)
    flat = v.squeeze()
    is_1d = flat.ndim == 1 and 12 <= flat.shape[0] <= 60
    hint = any(s in k.lower() for s in ("weight_", "weights", "layer_weight", "cam", "_k", "_v", "softmax", "ll", "att"))
    if is_1d and (hint or "back" in k.lower() or "pool" in k.lower() or "mhfa" in k.lower() or "weight" in k.lower()):
        cands[k] = flat.float().numpy()
        print(f"  {k:55s} shape={sh}")

if not cands:
    # fallback: show ALL 1-D tensors of length 12..60
    print("  (no name-hinted; showing ALL 1-D tensors len 12..60)")
    for k, v in sd.items():
        if torch.is_tensor(v) and v.squeeze().ndim == 1 and 12 <= v.squeeze().shape[0] <= 60:
            cands[k] = v.squeeze().float().numpy()
            print(f"  {k:55s} shape={tuple(v.shape)}")

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

print("\n=== per-layer softmax weights (which layers dominate) ===")
for k, raw in cands.items():
    w = softmax(raw)
    order = np.argsort(-w)
    print(f"\n[{k}]  n_layers={len(w)}")
    print("  raw   min/max:", round(float(raw.min()), 4), "/", round(float(raw.max()), 4))
    print("  softmax per layer:", " ".join(f"{x:.3f}" for x in w))
    print("  top-5 layers (idx:weight):", ", ".join(f"L{int(i)}:{w[i]:.3f}" for i in order[:5]))
    # cumulative mass of top-k
    cum = np.cumsum(w[order])
    for kk in (1, 3, 5):
        if kk <= len(w):
            print(f"  top-{kk} layers hold {cum[kk-1]*100:.1f}% of weight")

# 2) also print the full set of backend/pooling keys for context
print("\n=== all back-end / pooling / mhfa keys (shapes) ===")
for k, v in sd.items():
    if any(s in k.lower() for s in ("back", "pool", "mhfa", "head")) and torch.is_tensor(v):
        print(f"  {k:55s} {tuple(v.shape)}")
