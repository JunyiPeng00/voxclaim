#!/usr/bin/env python3
"""Stage 2 (host: matplotlib only). Renders the embedding-space visualization:
columns = FULL embedding vs NAMED-ORTHOGONAL RESIDUAL; rows = colored by gender vs by speaker.
Output: paper/icassp/figs/fig_embed.{pdf,png}
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = np.load(os.path.join(ROOT, "outputs/figs_cache/embed_viz_coords.npz"), allow_pickle=True)
OUT = os.path.join(ROOT, "paper/icassp/figs")
os.makedirs(OUT, exist_ok=True)

xyF, xyR = D["xy_full"], D["xy_resid"]
spk, gender = D["spk"], D["gender"]

spk_list = sorted(set(spk.tolist()))
cmap = plt.get_cmap("tab20")
spk_color = {s: cmap(i % 20) for i, s in enumerate(spk_list)}
gcol = {"male": "#1E448A", "female": "#C23B3B"}

fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.7))
panels = [
    (axes[0, 0], xyF, "gender", "(a) Full --- by gender"),
    (axes[0, 1], xyR, "gender", "(b) Residual --- by gender"),
    (axes[1, 0], xyF, "spk", "(c) Full --- by speaker"),
    (axes[1, 1], xyR, "spk", "(d) Residual --- by speaker"),
]
for ax, xy, mode, title in panels:
    if mode == "gender":
        for g, c in gcol.items():
            m = gender == g
            ax.scatter(xy[m, 0], xy[m, 1], s=1.1, c=[c], alpha=0.55, lw=0, label=g)
    else:
        ax.scatter(xy[:, 0], xy[:, 1], s=1.1, c=[spk_color[s] for s in spk], alpha=0.6, lw=0)
    ax.set_title(title, fontsize=7, pad=2.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color("#999999")
axes[0, 0].legend(fontsize=5.6, frameon=False, loc="lower left", handletextpad=0.1,
                  borderaxespad=0.1, markerscale=4)
fig.tight_layout(pad=0.35, h_pad=0.7, w_pad=0.5)
fig.savefig(os.path.join(OUT, "fig_embed.pdf"))
fig.savefig(os.path.join(OUT, "fig_embed.png"), dpi=300)
print("saved", OUT + "/fig_embed.{pdf,png}")
