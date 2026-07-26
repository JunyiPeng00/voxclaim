#!/usr/bin/env python3
"""Fig.1 system overview, CVPR style (v4): minimal text, glyphs + legend instead of in-box prose."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper/icassp/figs")

BLUE_E, BLUE_F, BLUE_D = "#2F6BBF", "#E8F0FB", "#1D4E94"
RED_E = "#C25450"
GRAY_E, GRAY_F = "#8A8F98", "#F4F5F7"
GREEN = "#1E8E5A"
INK, SUB, AR = "#1F2937", "#4B5563", "#56607A"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.1, 2.55))
ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")

def box(x0, y0, x1, y1, title, edge=BLUE_E, fill="#FFFFFF", lw=1.1, tfs=7.2,
        dashed=False, tcol=None, dy=0.0):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                 boxstyle="round,pad=0,rounding_size=0.8",
                 fc=fill, ec=edge, lw=lw, ls=(0, (4, 2.2)) if dashed else "solid", zorder=3))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, title, ha="center", va="center",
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

def sigma(cx, cy, r=1.45):
    ax.add_patch(Circle((cx, cy), r, fc="#FFFFFF", ec="#9DB8DC", lw=1.0, zorder=3))
    ax.text(cx, cy, r"$\sigma$", ha="center", va="center", fontsize=7.0, color=BLUE_D, zorder=4)

# bands
ax.add_patch(FancyBboxPatch((12.0, 12.6), 74.0, 22.8, boxstyle="round,pad=0,rounding_size=1.1",
             fc="#F4F8FD", ec="#C9DAF0", lw=0.9, zorder=0))
ax.text(13.4, 33.4, "deterministic · perception + decision", fontsize=6.4, color=BLUE_D,
        fontweight="bold", va="center", zorder=1)
ax.add_patch(FancyBboxPatch((12.0, 0.6), 74.0, 9.6, boxstyle="round,pad=0,rounding_size=1.1",
             fc="#FDF6F5", ec="#EDCFCD", lw=0.9, zorder=0))
ax.text(13.4, 8.3, "LLM · narration only", fontsize=6.4, color=RED_E,
        fontweight="bold", va="center", zorder=1)

# audio
rng = np.random.default_rng(7)
for off, col in ((27.0, BLUE_D), (21.5, "#7A2E2B")):
    t = np.linspace(0, 1, 160)
    env = np.exp(-((t - 0.45) ** 2) / 0.09) + 0.5 * np.exp(-((t - 0.8) ** 2) / 0.02)
    y = env * np.sin(2 * np.pi * 11 * t + rng.uniform(0, 3)) * 1.6
    ax.plot(2.0 + t * 7.2, off + y, color=col, lw=0.7, zorder=3)
ax.text(5.6, 17.6, "audio pair", fontsize=6.2, color=INK, ha="center", fontweight="bold")

# tiers (title-only + glyph)
box(15.0, 25.4, 33.0, 30.6, "T1 · traits", dy=0.9)
box(15.0, 19.0, 33.0, 24.2, "T2 · phonetic style", dy=0.9)
box(15.0, 12.6, 33.0, 17.8, "T3 · residual", dy=0.9)
for cx in (21.2, 24.0, 26.8):
    col = {21.2: "#5B8DD9", 24.0: "#C99046", 26.8: "#7FAF6B"}[cx]
    ax.add_patch(FancyBboxPatch((cx - 1.2, 26.3), 2.4, 1.2, boxstyle="round,pad=0,rounding_size=0.4",
                 fc=col, ec="none", alpha=0.55, zorder=4))
t = np.linspace(0, 1, 90)
ax.plot(20.0 + t * 8.0, 20.4 + 0.65 * np.sin(2 * np.pi * 3 * t), color="#5B8DD9", lw=1.0, zorder=4)
sc = rng.normal(0, 0.42, (12, 2))
ax.scatter(24.0 + sc[:, 0] * 1.4 + np.repeat([-2.4, 0.0, 2.4], 4), 14.1 + sc[:, 1] * 0.9,
           s=2.5, c=list(np.repeat(["#5B8DD9", "#C99046", "#7FAF6B"], 4)), zorder=4)

for yc in (28.0, 21.6, 15.2):
    arrow((9.6, 24.3), (15.0, yc))
    arrow((33.0, yc), (37.3, yc))
    sigma(38.9, yc)
    arrow((40.5, yc), (45.5, 21.6 + (yc - 21.6) * 0.25), rad=-0.10 if yc != 21.6 else 0.0)

box(45.5, 17.6, 58.5, 25.6, "LR fusion  $\\Sigma$", edge=BLUE_D, fill=BLUE_F, lw=1.4, tfs=7.4)
ax.text(52.0, 16.1, "weight $\\to$ T3", fontsize=5.8, color=BLUE_D, ha="center", style="italic")

box(63.5, 18.1, 82.5, 25.1, "verdict + trace", edge=BLUE_D, lw=1.2)
arrow((58.5, 21.6), (63.5, 21.6), lw=1.2)
ax.add_patch(FancyBboxPatch((78.7, 20.3), 2.2, 3.0, boxstyle="round,pad=0,rounding_size=0.15",
             fc="#FFFFFF", ec=SUB, lw=0.7, zorder=4))
for ly in (21.0, 21.8, 22.6):
    ax.plot([79.2, 80.4], [ly, ly], color=SUB, lw=0.5, zorder=5)

# LLM band
box(15.0, 1.8, 40.0, 7.4, "audio-LLM narrator", edge=RED_E, lw=1.2, dashed=True, tcol=RED_E, dy=0.9)
ax.text(27.5, 3.4, "(Qwen3-Omni)", fontsize=5.4, color=RED_E, ha="center", zorder=4)
box(45.0, 1.8, 63.0, 7.4, "verifier", edge=GRAY_E, fill=GRAY_F, lw=1.2, dy=0.9)
for i in range(4):
    ax.text(50.2 + i * 2.5, 3.3, "✓", fontsize=6.5, color=GREEN, ha="center", va="center",
            zorder=4, fontweight="bold")
box(68.0, 2.3, 82.5, 6.9, "forensic report", edge=GRAY_E, lw=1.0, tfs=6.8)
arrow((40.0, 4.6), (45.0, 4.6))
arrow((63.0, 4.6), (68.0, 4.6))

polyline([(5.6, 19.5), (5.6, 4.6), (15.0, 4.6)], color=RED_E, dashed=True)
polyline([(73.0, 18.1), (73.0, 11.3), (27.5, 11.3), (27.5, 7.4)], color=AR)

# legend
lx, ly = 87.6, 35.0
ax.text(lx, ly, "legend", fontsize=6.2, color=INK, fontweight="bold", va="top")
items = [
    ("tags", "T1: gender · age ·\naccent · pitch band"),
    ("wave", "T2: VQ$_{25}$ · F0 · LTF/LTAS"),
    ("dots", "T3: AS-Norm cosine\n+ nearest exemplar"),
    ("sig", "logistic calib. $\\to$ log-LR"),
    ("arr", "tool evidence"),
    ("rarr", "audio (heard only)"),
    ("chk", "checks: verdict, numbers,\nno percepts, LR form"),
]
yy = ly - 3.0
for kind, text in items:
    if kind == "tags":
        for k, col in enumerate(("#5B8DD9", "#C99046", "#7FAF6B")):
            ax.add_patch(FancyBboxPatch((lx + k * 1.3, yy - 0.5), 1.0, 1.0,
                         boxstyle="round,pad=0,rounding_size=0.3", fc=col, ec="none", alpha=0.55))
    elif kind == "wave":
        tt = np.linspace(0, 1, 60)
        ax.plot(lx + tt * 3.4, yy + 0.5 * np.sin(2 * np.pi * 3 * tt), color="#5B8DD9", lw=0.9)
    elif kind == "dots":
        ss = rng.normal(0, 0.32, (9, 2))
        ax.scatter(lx + 1.7 + ss[:, 0] * 2.2, yy + ss[:, 1] * 0.8, s=1.8,
                   c=list(np.repeat(["#5B8DD9", "#C99046", "#7FAF6B"], 3)))
    elif kind == "sig":
        sigma(lx + 1.6, yy, r=1.05)
    elif kind == "arr":
        arrow((lx, yy), (lx + 3.4, yy))
    elif kind == "rarr":
        arrow((lx, yy), (lx + 3.4, yy), color=RED_E, dashed=True)
    elif kind == "chk":
        ax.text(lx + 1.4, yy, "✓", fontsize=6.6, color=GREEN, ha="center", va="center", fontweight="bold")
    nlines = text.count("\n") + 1
    ax.text(lx + 4.4, yy, text, fontsize=5.3, color=SUB, va="center", linespacing=1.25)
    yy -= 2.6 + (nlines - 1) * 1.6

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v4")
