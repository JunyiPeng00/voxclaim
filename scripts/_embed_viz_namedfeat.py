#!/usr/bin/env python3
"""Stage 1b (container): t-SNE of the RAW named-feature vectors (T1 one-hot + standardised T2
VQ25+F0dyn) for Vox1-O utterances — the actual inputs of the named scorers. Appends xy_namedfeat."""
import json
import numpy as np
from sklearn.manifold import TSNE

ROOT = "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner"
OUT = f"{ROOT}/outputs/figs_cache/embed_viz_coords.npz"
F0_KEYS = ["mean_hz","median_hz","std_hz","range_hz","p05_hz","p95_hz",
           "declination_slope_hz_per_s","delta_mean_abs_hz","delta_std_hz","voiced_fraction"]
TRAITS = ["gender","age_range","accent","pitch_level"]

prev = dict(np.load(OUT, allow_pickle=True))
utt_ids = [str(u) for u in prev["utt_ids"]]

vq = {}
for line in open(f"{ROOT}/outputs/verbalizability_vox1o/cache/vq25.jsonl"):
    r = json.loads(line); vq[str(r["utt_id"])] = r["values"]
f0 = {}
for line in open(f"{ROOT}/outputs/verbalizability_vox1o_pitchfix/cache/f0dyn.jsonl"):
    r = json.loads(line); f0[str(r["utt_id"])] = r["features"]
t1 = {}
for line in open(f"{ROOT}/outputs/verbalizability_vox1o_pitchfix/cache/t1.jsonl"):
    r = json.loads(line); t1[str(r["utt_id"])] = r["traits"]

cats = {n: sorted({t1[u][n] for u in utt_ids}) for n in TRAITS}
def onehot(u):
    v = []
    for n in TRAITS:
        row = [0.0]*len(cats[n]); row[cats[n].index(t1[u][n])] = 1.0; v += row
    return v

X = []
for u in utt_ids:
    f = f0[u]
    f0v = [float(f[k]) if f.get(k) is not None else np.nan for k in F0_KEYS]
    X.append(onehot(u) + list(map(float, vq[u])) + f0v)
X = np.asarray(X, dtype=np.float64)
med = np.nanmedian(X, axis=0)
ind = np.where(~np.isfinite(X)); X[ind] = np.take(med, ind[1])
X = (X - X.mean(0)) / (X.std(0) + 1e-8)

print("t-SNE named features ...", X.shape, flush=True)
xy = TSNE(n_components=2, perplexity=35, init="pca", learning_rate="auto",
          random_state=606060, metric="cosine").fit_transform(X)
prev["xy_namedfeat"] = xy
np.savez_compressed(OUT, **prev)
print("updated", OUT)
