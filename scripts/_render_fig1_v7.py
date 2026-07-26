#!/usr/bin/env python3
"""Fig.1 v7 — the minimal-pair design, an SV-professor's cut.
Top strip: deterministic system (tools -> calibrated LR head -> verdict; budget mini-bars).
Bottom: the perception probe as a MINIMAL PAIR — two narrator arms receive the SAME
structured evidence; the only difference is the audio. Audio-off: 0.24% voice claims.
Audio-on: words grounded, voice fabricated (91.5%). Footer: the causal takeaway."""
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
GREEN, GREEN_F = "#1E8E5A", "#EBF6F0"
INK, SUB, AR = "#1F2937", "#4B5563", "#56607A"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.1, 2.95))
ax.set_xlim(0, 100); ax.set_ylim(0, 41); ax.axis("off")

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

def wave(x, y, w, col, amp=1.4, lw=0.8):
    rng = np.random.default_rng(int(x * 7 + y))
    t = np.linspace(0, 1, 140)
    env = np.exp(-((t - 0.45) ** 2) / 0.09) + 0.5 * np.exp(-((t - 0.8) ** 2) / 0.02)
    ax.plot(x + t * w, y + env * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 3)) * amp,
            color=col, lw=lw, zorder=4)

# ===== headline =====
txt(50, 39.4, "It hears the words — not the voice.", fs=8.4, col=INK, bold=True, ha="center")

# ===== top strip: deterministic system =====
box(1.0, 26.0, 99.0, 37.2, "#C9DAF0", "#F4F8FD", lw=0.9, r=1.1, z=0)
txt(2.6, 35.6, "deterministic system: perception in tools, decision in a calibrated LR head",
    fs=5.9, col=BLUE_D, bold=True)
wave(2.6, 32.2, 7.5, BLUE_D); wave(2.6, 29.2, 7.5, "#8A4A3B")
txt(6.4, 27.3, "two DIFFERENT speakers", fs=4.9, col=INK, bold=True, ha="center")
arrow((10.8, 30.8), (14.0, 30.8), color=AR)

box(14.0, 27.7, 30.0, 33.9, BLUE_E)
txt(22.0, 32.4, "comparators T1·T2·T3", fs=5.8, col=INK, bold=True, ha="center")
txt(22.0, 30.4, "traits · style · residual", fs=5.0, col=SUB, ha="center")
txt(22.0, 28.7, "each $\\to$ calibrated log-LR", fs=5.0, col=SUB, ha="center")

# budget mini-bars chip
box(33.0, 27.7, 62.0, 33.9, "#C9DAF0")
txt(34.4, 32.6, "named", fs=5.0, col=SUB)
ax.add_patch(FancyBboxPatch((41.5, 31.9), 14.5, 1.3, boxstyle="round,pad=0,rounding_size=0.35",
             fc="#B9CCE6", ec="none", zorder=4))
txt(56.8, 32.6, "≈19% EER", fs=4.9, col=SUB)
txt(34.4, 30.0, "residual", fs=5.0, col=BLUE_D, bold=True)
ax.add_patch(FancyBboxPatch((41.5, 29.3), 0.4, 1.3, boxstyle="round,pad=0,rounding_size=0.2",
             fc=BLUE_D, ec="none", zorder=4))
txt(42.8, 30.0, "0.23% EER — carries the decision", fs=4.9, col=BLUE_D, bold=True)
txt(47.5, 28.4, "the verbalizability budget", fs=4.6, col=SUB, ha="center", style="italic")
arrow((30.0, 30.8), (33.0, 30.8), color=AR)

box(65.0, 27.7, 98.0, 33.9, BLUE_D, lw=1.3)
txt(81.5, 32.4, "verdict + structured evidence trace", fs=5.8, col=INK, bold=True, ha="center")
txt(81.5, 30.2, "log-LR $=-1.48$ $\\Rightarrow$ DIFFERENT  ✓ correct", fs=5.5, col=GREEN, ha="center")
txt(81.5, 28.6, "decisive tier: T3 residual", fs=4.8, col=SUB, ha="center")
arrow((62.0, 30.8), (65.0, 30.8), color=AR)

# ===== minimal pair =====
txt(50, 23.9, "the perception probe — a minimal pair over all 37,611 trials", fs=6.2, col=INK,
    bold=True, ha="center")
# same evidence into both arms
arrow((74.0, 26.0), (26.5, 21.6), color=AR, rad=0.12)
arrow((78.0, 26.0), (72.0, 21.7), color=AR, rad=-0.06)
txt(50.0, 21.9, "same structured evidence", fs=4.9, col=AR, ha="center")

# Arm 1: audio OFF
box(4.0, 5.6, 44.0, 19.6, GRAY_E, GRAY_F, lw=1.2)
txt(5.8, 18.0, "narrator, audio OFF", fs=6.4, col=INK, bold=True)
txt(5.8, 15.7, "reads the evidence; hears nothing", fs=5.1, col=SUB, style="italic")
txt(5.8, 13.2, "“verdict: reject — decisive tier T3”", fs=5.6, col=INK, style="italic")
txt(5.8, 11.2, "restated faithfully · silent about the voice", fs=5.0, col=SUB)
box(5.8, 6.6, 41.5, 9.4, GREEN, GREEN_F, lw=0.9, r=0.5)
txt(23.65, 8.0, "voice claims:  0.24% of trials", fs=5.6, col=GREEN, bold=True, ha="center")

# the only difference
box(45.8, 9.0, 54.2, 16.4, RED_E, "#FFFFFF", lw=1.1, dashed=True, r=0.8)
wave(46.8, 13.6, 6.4, RED_E, amp=1.0, lw=0.8)
txt(50.0, 11.0, "+ audio", fs=5.8, col=RED_E, bold=True, ha="center")
txt(50.0, 7.3, "the only difference", fs=5.2, col=RED_E, ha="center", style="italic")
arrow((54.2, 12.7), (56.0, 12.7), color=RED_E, dashed=True)

# Arm 2: audio ON
box(56.0, 5.6, 96.0, 19.6, RED_E, RED_F, lw=1.2)
txt(57.8, 18.0, "narrator, audio ON", fs=6.4, col=RED_E, bold=True)
txt(57.8, 15.7, "same evidence + hears both recordings", fs=5.1, col=SUB, style="italic")
txt(57.8, 13.4, "✓ “… Lady Bird and President Johnson …”", fs=5.5, col=GREEN)
txt(57.8, 11.4, "✗ “similar pitch and cadence — the same speaker”", fs=5.5, col=RED_E)
box(57.8, 6.6, 75.4, 9.4, GREEN, "#FFFFFF", lw=0.9, r=0.5)
txt(66.6, 8.0, "words: 82% grounded", fs=5.4, col=GREEN, bold=True, ha="center")
box(77.0, 6.6, 94.4, 9.4, RED_E, "#FFFFFF", lw=0.9, r=0.5)
txt(85.7, 8.0, "voice: 91.5% fabricated", fs=5.4, col=RED_E, bold=True, ha="center")

# ===== footer takeaway =====
box(4.0, 0.6, 96.0, 3.4, GRAY_E, "#FFFFFF", lw=0.9, r=0.6)
txt(50.0, 2.0, "hearing the audio is what induces the fabrication (0.24% → 91.5%)  —  so the verifier "
    "rejects voice claims, and the calibrated head decides", fs=5.7, col=INK, ha="center")

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v7")
