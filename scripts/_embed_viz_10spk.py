#!/usr/bin/env python3
"""10-speaker version (container): re-run t-SNE on the subset for a clean layout.
Picks the 5 male + 5 female Vox1-O speakers with the most utterances."""
import json
from collections import Counter, defaultdict
import numpy as np
from sklearn.manifold import TSNE

ROOT = "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner"
OUT = f"{ROOT}/outputs/figs_cache/embed_viz_coords_10spk.npz"
F0_KEYS = ["mean_hz","median_hz","std_hz","range_hz","p05_hz","p95_hz",
           "declination_slope_hz_per_s","delta_mean_abs_hz","delta_std_hz","voiced_fraction"]
TRAITS = ["gender","age_range","accent","pitch_level"]

d = np.load(f"{ROOT}/outputs/verbalizability_w2vbert/cache/vox1o_trial_w2vbert_embeddings.npz", allow_pickle=True)
utt_all = [str(u) for u in d["utt_ids"]]; emb_all = d["embeddings"].astype(np.float64)
f = np.load(f"{ROOT}/outputs/verbalizability_w2vbert/cache/named_direction_fit_w2vbert.npz", allow_pickle=True)
mean, basis = f["embedding_mean"].astype(np.float64), f["basis"].astype(np.float64)

t1 = {}
for line in open(f"{ROOT}/outputs/verbalizability_vox1o_pitchfix/cache/t1.jsonl"):
    r = json.loads(line); t1[str(r["utt_id"])] = r["traits"]
vq = {}
for line in open(f"{ROOT}/outputs/verbalizability_vox1o/cache/vq25.jsonl"):
    r = json.loads(line); vq[str(r["utt_id"])] = r["values"]
f0 = {}
for line in open(f"{ROOT}/outputs/verbalizability_vox1o_pitchfix/cache/f0dyn.jsonl"):
    r = json.loads(line); f0[str(r["utt_id"])] = r["features"]

spk_all = [u.split("/")[0] for u in utt_all]
by_spk = defaultdict(list)
for u, s in zip(utt_all, spk_all):
    by_spk[s].append(u)
spk_gender = {s: Counter(t1[u]["gender"] for u in us).most_common(1)[0][0] for s, us in by_spk.items()}
counts = Counter(spk_all)
males = [s for s, _ in counts.most_common() if spk_gender[s] == "male"][:5]
females = [s for s, _ in counts.most_common() if spk_gender[s] == "female"][:5]
keep = set(males + females)
print("speakers:", males, "+", females)

idx = [i for i, s in enumerate(spk_all) if s in keep]
utt = [utt_all[i] for i in idx]
centered = emb_all[idx] - mean
resid = centered - (centered @ basis) @ basis.T

cats = {n: sorted({t1[u][n] for u in utt}) for n in TRAITS}
def onehot(u):
    v = []
    for n in TRAITS:
        row = [0.0]*len(cats[n]); row[cats[n].index(t1[u][n])] = 1.0; v += row
    return v
X = []
for u in utt:
    fe = f0[u]
    f0v = [float(fe[k]) if fe.get(k) is not None else np.nan for k in F0_KEYS]
    X.append(onehot(u) + list(map(float, vq[u])) + f0v)
X = np.asarray(X, dtype=np.float64)
med = np.nanmedian(X, axis=0); ind = np.where(~np.isfinite(X)); X[ind] = np.take(med, ind[1])
X = (X - X.mean(0)) / (X.std(0) + 1e-8)

def tsne(x, perp):
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    return TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto",
                random_state=606060, metric="cosine").fit_transform(x)

print("n =", len(utt), "; t-SNE named feats ...", flush=True)
xy_named = tsne(X, 30)
print("t-SNE residual ...", flush=True)
xy_resid = tsne(resid, 30)
np.savez_compressed(OUT, xy_namedfeat=xy_named, xy_resid=xy_resid,
                    spk=np.array([u.split("/")[0] for u in utt]),
                    gender=np.array([t1[u]["gender"] for u in utt]),
                    utt_ids=np.array(utt, dtype=object))
print("saved", OUT)
