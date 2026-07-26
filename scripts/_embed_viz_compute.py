#!/usr/bin/env python3
"""Stage 1 (run INSIDE the container: needs sklearn). Computes t-SNE coordinates of the
W2V-BERT Vox1-O utterance embeddings, for FULL space and NAMED-ORTHOGONAL RESIDUAL space,
plus per-utterance labels (speaker, gender, pitch band). Saves one npz for the host-side renderer.
"""
import json
import numpy as np
from sklearn.manifold import TSNE

ROOT = "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner"
EMB = f"{ROOT}/outputs/verbalizability_w2vbert/cache/vox1o_trial_w2vbert_embeddings.npz"
FIT = f"{ROOT}/outputs/verbalizability_w2vbert/cache/named_direction_fit_w2vbert.npz"
T1 = f"{ROOT}/outputs/verbalizability_vox1o_pitchfix/cache/t1.jsonl"
OUT = f"{ROOT}/outputs/figs_cache/embed_viz_coords.npz"

import os
os.makedirs(os.path.dirname(OUT), exist_ok=True)

d = np.load(EMB, allow_pickle=True)
utt_ids = [str(u) for u in d["utt_ids"]]
emb = d["embeddings"].astype(np.float64)

f = np.load(FIT, allow_pickle=True)
mean, basis = f["embedding_mean"].astype(np.float64), f["basis"].astype(np.float64)
centered = emb - mean
resid = centered - (centered @ basis) @ basis.T

traits = {}
with open(T1) as fh:
    for line in fh:
        r = json.loads(line)
        traits[str(r["utt_id"])] = (r["traits"]["gender"], r["traits"]["pitch_level"])

spk = np.array([u.split("/")[0] for u in utt_ids])
gender = np.array([traits.get(u, ("?", "?"))[0] for u in utt_ids])
pitch = np.array([traits.get(u, ("?", "?"))[1] for u in utt_ids])

def tsne(x):
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    return TSNE(n_components=2, perplexity=35, init="pca", learning_rate="auto",
                random_state=606060, metric="cosine").fit_transform(x)

print("t-SNE full ...", flush=True)
xy_full = tsne(centered)
print("t-SNE residual ...", flush=True)
xy_resid = tsne(resid)

np.savez_compressed(OUT, xy_full=xy_full, xy_resid=xy_resid, spk=spk, gender=gender,
                    pitch=pitch, utt_ids=np.array(utt_ids, dtype=object))
print("saved", OUT, "n =", len(utt_ids), "speakers =", len(set(spk.tolist())))

# --- appended: named-component t-SNE (BB^T e), for the named-vs-residual layout ---
named_comp = (centered @ basis) @ basis.T
print("t-SNE named component ...", flush=True)
xy_named = tsne(named_comp)
prev = dict(np.load(OUT, allow_pickle=True))
prev["xy_named"] = xy_named
np.savez_compressed(OUT, **prev)
print("updated", OUT)
