#!/usr/bin/env python3
"""Fig.1 system overview, CVPR style (v2): flat pastel modules, full-width pipeline.
Top band = deterministic perception+decision; bottom band = verifier-gated LLM narration.
Routing uses the inter-band corridor so no arrow crosses a box."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper/icassp/figs")
os.makedirs(OUT, exist_ok=True)

BLUE_E, BLUE_F, BLUE_D = "#2F6BBF", "#E8F0FB", "#1D4E94"
RED_E = "#C25450"
GRAY_E, GRAY_F = "#8A8F98", "#F4F5F7"
GREEN = "#1E8E5A"
INK, SUB, AR = "#1F2937", "#4B5563", "#56607A"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.1, 2.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")


def box(x0, y0, x1, y1, title, sub=None, edge=BLUE_E, fill="#FFFFFF", lw=1.1,
        tfs=7.4, sfs=5.7, dashed=False, tcol=None, scol=SUB):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                 boxstyle="round,pad=0,rounding_size=0.8",
                 fc=fill, ec=edge, lw=lw, ls=(0, (4, 2.2)) if dashed else "solid", zorder=3))
    cy = (y0 + y1) / 2
    if sub:
        ax.text((x0 + x1) / 2, cy + (y1 - y0) * 0.21, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=tcol or INK, zorder=4)
        ax.text((x0 + x1) / 2, cy - (y1 - y0) * 0.21, sub, ha="center", va="center",
                fontsize=sfs, color=scol, zorder=4, linespacing=1.4)
    else:
        ax.text((x0 + x1) / 2, cy, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=tcol or INK, zorder=4)


def arrow(p0, p1, color=AR, lw=1.0, dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7,
                 fc=color, ec=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
                 connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=2, shrinkB=2))


def polyline(pts, color=AR, lw=1.0, dashed=False):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
            solid_capstyle="round", zorder=2)
    arrow(pts[-2], pts[-1], color=color, lw=lw, dashed=dashed)


# ===== bands =====
ax.add_patch(FancyBboxPatch((12.5, 12.2), 86.0, 27.3, boxstyle="round,pad=0,rounding_size=1.1",
             fc="#F4F8FD", ec="#C9DAF0", lw=0.9, zorder=0))
ax.text(14.0, 37.6, "DETERMINISTIC  ·  perception in tools, decision in a calibrated LR head",
        fontsize=6.2, color=BLUE_D, fontweight="bold", va="center", zorder=1)
ax.add_patch(FancyBboxPatch((12.5, 0.5), 86.0, 10.0, boxstyle="round,pad=0,rounding_size=1.1",
             fc="#FDF6F5", ec="#EDCFCD", lw=0.9, zorder=0))
ax.text(14.0, 9.2, "EXPLANATION  ·  it hears, but it does not decide with its ears",
        fontsize=6.2, color=RED_E, fontweight="bold", va="center", zorder=1)

# ===== audio input =====
rng = np.random.default_rng(7)
for off, col, lab in ((31.0, BLUE_D, "enrol"), (25.0, "#7A2E2B", "test")):
    t = np.linspace(0, 1, 160)
    env = np.exp(-((t - 0.45) ** 2) / 0.09) + 0.5 * np.exp(-((t - 0.8) ** 2) / 0.02)
    y = env * np.sin(2 * np.pi * 11 * t + rng.uniform(0, 3)) * 1.7
    ax.plot(2.2 + t * 7.4, off + y, color=col, lw=0.7, zorder=3)
    ax.text(1.9, off, lab, fontsize=5.9, color=col, ha="right", va="center", zorder=3)
ax.text(5.9, 20.8, "audio pair", fontsize=6.1, color=INK, ha="center", fontweight="bold")

# ===== tiers =====
box(15.5, 29.3, 37.5, 35.7, "T1 · categorical traits",
    "gender · age · accent · pitch band\n(3-tool consensus pitch)")
box(15.5, 21.3, 37.5, 27.7, "T2 · phonetic style",
    "VQ$_{25}$ · F0 dynamics · LTF · LTAS")
box(15.5, 13.3, 37.5, 19.7, "T3 · residual",
    "full-embedding AS-Norm cosine\n+ nearest residual exemplar")

# calibration chips + LRs
for yc, lab in ((32.5, "LR$_1$"), (24.5, "LR$_2$"), (16.5, "LR$_3$")):
    box(40.5, yc - 1.7, 50.0, yc + 1.7, "logistic calib.", edge="#9DB8DC", lw=0.9, tfs=6.2)
    arrow((37.5, yc), (40.5, yc))
    arrow((50.0, yc), (54.0, 24.5 + (yc - 24.5) * 0.30), rad=-0.10 if yc != 24.5 else 0.0)
    ax.text(51.4, yc + 1.9, lab, fontsize=5.8, color=AR, ha="center")

# fusion + verdict
box(54.0, 18.5, 68.0, 30.5, "LR fusion head",
    "logistic over (LR$_1$,LR$_2$,LR$_3$)\nweight falls on residual T3",
    edge=BLUE_D, fill=BLUE_F, lw=1.4, tfs=7.6)
box(73.0, 20.0, 96.0, 29.0, "Verdict + trace",
    "accept / reject · total log-LR\nstrength · decisive tier · exemplar",
    edge=BLUE_D, lw=1.2)
arrow((68.0, 24.5), (73.0, 24.5), lw=1.2)

# audio -> tiers
for yc in (32.5, 24.5, 16.5):
    arrow((10.3, 28.0), (15.5, yc))

# ===== LLM band =====
box(15.5, 1.6, 46.5, 8.0, "Qwen3-Omni narrator",
    "hears both recordings · narrates tool evidence\nno values · no verdict · no perceptual claims",
    edge=RED_E, lw=1.2, dashed=True, tcol=RED_E)
box(51.5, 1.6, 74.5, 8.0, "Verifier",
    "✓ verdict = head  ✓ numbers = tools\n✓ no percepts  ✓ LR, not posterior",
    edge=GRAY_E, fill=GRAY_F, lw=1.2, scol=GREEN)
box(79.5, 2.4, 96.0, 7.2, "forensic report", "calibrated LR statement",
    edge=GRAY_E, lw=1.0, tfs=6.9, sfs=5.7)
arrow((46.5, 4.8), (51.5, 4.8))
arrow((74.5, 4.8), (79.5, 4.8))

# audio (dashed red) into narrator, routed left of the bands
polyline([(6.0, 22.9), (6.0, 4.8), (15.5, 4.8)], color=RED_E, dashed=True)
ax.text(7.0, 6.0, "audio", fontsize=5.7, color=RED_E)

# structured evidence: verdict -> corridor -> narrator
polyline([(84.5, 20.0), (84.5, 11.2), (31.0, 11.2), (31.0, 8.0)], color=AR)
ax.text(57.5, 11.9, "structured evidence", fontsize=5.7, color=AR, ha="center")

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v2")
