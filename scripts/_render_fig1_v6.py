#!/usr/bin/env python3
"""Fig.1 v6 — one glance, one story: same audio pair, two paths, opposite outcomes.
Top: audio-LLM by ear -> words right, voice wrong (X). Bottom: calibrated tools ->
named near chance vs residual (mini bar contrast) -> correct (check). Footer: ours."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper/icassp/figs")

BLUE_E, BLUE_F, BLUE_D = "#2F6BBF", "#E8F0FB", "#1D4E94"
RED_E, RED_F = "#C25450", "#FDF2F1"
GRAY_E, GRAY_F = "#8A8F98", "#F4F5F7"
GREEN = "#1E8E5A"
INK, SUB, AR = "#1F2937", "#4B5563", "#56607A"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.1, 2.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")

def box(x0, y0, x1, y1, edge, fill="#FFFFFF", lw=1.1, dashed=False, r=0.9, z=3):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                 boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=lw,
                 ls=(0, (4, 2.2)) if dashed else "solid", zorder=z))

def txt(x, y, s, fs=6.0, col=INK, bold=False, ha="left", style=None, z=4):
    ax.text(x, y, s, fontsize=fs, color=col, fontweight="bold" if bold else "normal",
            ha=ha, va="center", style=style or "normal", zorder=z)

def arrow(p0, p1, color=AR, lw=1.2, dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8,
                 fc=color, ec=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
                 connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=2, shrinkB=2))

# ===== headline =====
txt(50, 34.6, "It hears the words — not the voice.", fs=8.6, col=INK, bold=True, ha="center")

# ===== input: two different speakers =====
rng = np.random.default_rng(7)
for off, col, lab in ((27.0, BLUE_D, "speaker A"), (20.0, "#8A4A3B", "speaker B")):
    t = np.linspace(0, 1, 160)
    env = np.exp(-((t - 0.45) ** 2) / 0.09) + 0.5 * np.exp(-((t - 0.8) ** 2) / 0.02)
    ax.plot(2.0 + t * 10.0, off + env * np.sin(2 * np.pi * 11 * t + rng.uniform(0, 3)) * 1.8,
            color=col, lw=0.9, zorder=3)
    txt(7.0, off + 2.7, lab, fs=5.6, col=col, ha="center")
txt(7.0, 15.6, "two DIFFERENT speakers", fs=6.0, bold=True, ha="center")
txt(7.0, 13.7, "(same gender & accent)", fs=5.0, col=SUB, ha="center")

# ===== top path: LLM by ear =====
arrow((13.5, 24.5), (21.5, 27.0), color=RED_E, dashed=True, rad=-0.15)
box(21.5, 21.0, 71.0, 32.5, RED_E, RED_F, lw=1.2, dashed=True)
txt(23.2, 30.6, "audio-LLM, judging by ear", fs=6.6, col=RED_E, bold=True)
txt(23.2, 27.7, "✓ “… Lady Bird and President Johnson …”", fs=5.8, col=GREEN)
txt(26.6, 25.9, "the words — transcribed correctly", fs=5.0, col=SUB, style="italic")
txt(23.2, 23.9, "✗ “similar pitch and cadence — the same speaker”", fs=5.8, col=RED_E)
txt(26.6, 22.1, "the voice — fabricated", fs=5.0, col=SUB, style="italic")

txt(78.0, 27.6, "✗", fs=17, col=RED_E, bold=True, ha="center")
txt(78.0, 23.3, "wrong", fs=6.2, col=RED_E, bold=True, ha="center")
arrow((71.0, 26.7), (74.8, 26.9), color=RED_E, dashed=True)
txt(85.0, 28.6, "37,611 trials:", fs=5.0, col=SUB)
txt(85.0, 26.8, "words 82% grounded", fs=5.0, col=GREEN)
txt(85.0, 25.0, "voice 91.5% fabricated", fs=5.0, col=RED_E)

# ===== bottom path: calibrated tools =====
arrow((13.5, 22.5), (21.5, 14.5), color=BLUE_D, rad=0.15)
box(21.5, 4.0, 71.0, 17.5, BLUE_D, BLUE_F, lw=1.2)
txt(23.2, 15.6, "deterministic tools + calibrated LR head", fs=6.6, col=BLUE_D, bold=True)
# mini EER bars (the budget at a glance)
bx0 = 44.5
txt(23.2, 12.6, "named traits & style", fs=5.4, col=SUB)
ax.add_patch(FancyBboxPatch((bx0, 11.9), 17.0, 1.5, boxstyle="round,pad=0,rounding_size=0.4",
             fc="#B9CCE6", ec="none", zorder=4))
txt(62.3, 12.6, "≈19% EER", fs=5.2, col=SUB)
txt(23.2, 9.9, "un-nameable residual", fs=5.4, col=BLUE_D, bold=True)
ax.add_patch(FancyBboxPatch((bx0, 9.2), 0.45, 1.5, boxstyle="round,pad=0,rounding_size=0.2",
             fc=BLUE_D, ec="none", zorder=4))
txt(46.0, 9.9, "0.23% EER — carries the decision", fs=5.2, col=BLUE_D, bold=True)
txt(23.2, 6.3, "fused log-LR = −1.48  ⇒  DIFFERENT speakers", fs=6.0, col=INK, bold=True)

txt(78.0, 11.6, "✓", fs=17, col=GREEN, bold=True, ha="center")
txt(78.0, 7.3, "correct", fs=6.2, col=GREEN, bold=True, ha="center")
arrow((71.0, 10.7), (74.8, 10.9), color=BLUE_D)

# ===== footer: ours =====
box(21.5, 0.4, 98.5, 2.9, GRAY_E, GRAY_F, lw=0.9, r=0.6)
txt(60.0, 1.65, "ours:  the LLM never decides — it narrates the tool evidence behind a verifier  →  faithful forensic reports (99.6%)",
    fs=5.6, col=INK, ha="center")
arrow((46.25, 4.0), (46.25, 2.9), color=AR, lw=0.9)

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v6")
