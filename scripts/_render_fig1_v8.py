#!/usr/bin/env python3
"""Fig.1 v8 — input-explicit wiring. Evidence: orthogonal tree from the trace into BOTH
narrator arms (port glyphs). Audio: red dashed bypass from the source waveforms around the
cards, gated by '+ audio', entering ONLY the audio-ON arm. Footer: boxless takeaway line."""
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

def arrowhead(p0, p1, color, lw=1.2, dashed=False):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8,
                 fc=color, ec=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
                 zorder=2, shrinkA=0, shrinkB=0))

def route(pts, color=AR, lw=1.1, dashed=False):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
            solid_capstyle="round", zorder=2)
    arrowhead(pts[-2], pts[-1], color, lw, dashed)

def wave(x, y, w, col, amp=1.4, lw=0.8, seed=None):
    rng = np.random.default_rng(seed if seed is not None else int(x * 7 + y))
    t = np.linspace(0, 1, 140)
    env = np.exp(-((t - 0.45) ** 2) / 0.09) + 0.5 * np.exp(-((t - 0.8) ** 2) / 0.02)
    ax.plot(x + t * w, y + env * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 3)) * amp,
            color=col, lw=lw, zorder=4)

def docglyph(cx, cy, col=AR, s=1.0):
    ax.add_patch(FancyBboxPatch((cx - 0.8 * s, cy - 1.0 * s), 1.6 * s, 2.0 * s,
                 boxstyle="round,pad=0,rounding_size=0.12", fc="#FFFFFF", ec=col, lw=0.7, zorder=5))
    for k in (-0.35, 0.1, 0.55):
        ax.plot([cx - 0.45 * s, cx + 0.45 * s], [cy + k * s, cy + k * s], color=col, lw=0.45, zorder=6)

# ===== headline =====
txt(50, 39.4, "It hears the words — not the voice.", fs=8.4, col=INK, bold=True, ha="center")

# ===== top strip: deterministic system =====
box(1.0, 26.0, 99.0, 37.2, "#C9DAF0", "#F4F8FD", lw=0.9, r=1.1, z=0)
txt(2.6, 35.6, "deterministic system: perception in tools, decision in a calibrated LR head",
    fs=5.9, col=BLUE_D, bold=True)
wave(2.6, 32.2, 7.5, BLUE_D, seed=3); wave(2.6, 29.2, 7.5, "#8A4A3B", seed=9)
txt(3.2, 27.2, "two DIFFERENT speakers", fs=4.8, col=INK, bold=True)
route([(10.8, 30.8), (14.0, 30.8)])

box(14.0, 27.7, 30.0, 33.9, BLUE_E)
txt(22.0, 32.4, "comparators T1·T2·T3", fs=5.8, col=INK, bold=True, ha="center")
txt(22.0, 30.4, "traits · style · residual", fs=5.0, col=SUB, ha="center")
txt(22.0, 28.7, "each $\\to$ calibrated log-LR", fs=5.0, col=SUB, ha="center")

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
route([(30.0, 30.8), (33.0, 30.8)])

box(65.0, 27.7, 98.0, 33.9, BLUE_D, lw=1.3)
txt(81.5, 32.4, "verdict + structured evidence trace", fs=5.8, col=INK, bold=True, ha="center")
txt(81.5, 30.2, "log-LR $=-1.48$ $\\Rightarrow$ DIFFERENT  ✓ correct", fs=5.5, col=GREEN, ha="center")
txt(81.5, 28.6, "decisive tier: T3 residual", fs=4.8, col=SUB, ha="center")
route([(62.0, 30.8), (65.0, 30.8)])

# ===== minimal pair header =====
txt(50, 24.2, "the perception probe — a minimal pair over all 37,611 trials", fs=6.2, col=INK,
    bold=True, ha="center")

# ===== evidence tree (orthogonal): verdict -> corridor -> both card ports =====
ax.plot([81.5, 81.5], [27.7, 21.6], color=AR, lw=1.1, zorder=2)
ax.plot([24.0, 81.5], [21.6, 21.6], color=AR, lw=1.1, zorder=2)
route([(24.0, 21.6), (24.0, 19.6)])
route([(76.0, 21.6), (76.0, 19.6)])
docglyph(24.0, 20.55, s=0.85); docglyph(76.0, 20.55, s=0.85)
txt(52.5, 22.6, "structured evidence  (input to BOTH arms)", fs=4.9, col=AR, ha="center")

# ===== audio bypass (red dashed): source -> around the cards -> ONLY the ON arm =====
ax.plot([1.4, 1.4], [28.6, 4.4], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([1.4, 2.4], [28.6, 28.9], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([1.4, 50.0], [4.4, 4.4], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
route([(50.0, 4.4), (50.0, 8.6)], color=RED_E, dashed=True)
txt(26.0, 3.4, "audio — input to ONE arm only", fs=4.9, col=RED_E, ha="center")

# ===== Arm OFF =====
box(4.0, 5.6, 44.0, 19.6, GRAY_E, GRAY_F, lw=1.2)
txt(5.8, 18.0, "narrator, audio OFF", fs=6.4, col=INK, bold=True)
txt(5.8, 15.7, "input: evidence only — hears nothing", fs=5.1, col=SUB, style="italic")
txt(5.8, 13.2, "“verdict: reject — decisive tier T3”", fs=5.6, col=INK, style="italic")
txt(5.8, 11.2, "restated faithfully · silent about the voice", fs=5.0, col=SUB)
box(5.8, 6.6, 41.5, 9.4, GREEN, GREEN_F, lw=0.9, r=0.5)
txt(23.65, 8.0, "voice claims:  0.24% of trials", fs=5.6, col=GREEN, bold=True, ha="center")

# ===== the audio gate =====
box(46.4, 8.6, 53.6, 14.8, RED_E, "#FFFFFF", lw=1.1, dashed=True, r=0.8)
wave(47.3, 12.4, 5.6, RED_E, amp=0.9, lw=0.8, seed=3)
txt(50.0, 10.2, "+ audio", fs=5.6, col=RED_E, bold=True, ha="center")
txt(50.0, 16.6, "the only difference", fs=4.8, col=RED_E, ha="center", style="italic")
route([(53.6, 11.7), (56.0, 11.7)], color=RED_E, dashed=True)

# ===== Arm ON =====
box(56.0, 5.6, 96.0, 19.6, RED_E, RED_F, lw=1.2)
txt(57.8, 18.0, "narrator, audio ON", fs=6.4, col=RED_E, bold=True)
txt(57.8, 15.7, "input: same evidence + both recordings", fs=5.1, col=SUB, style="italic")
txt(57.8, 13.4, "✓ “… Lady Bird and President Johnson …”", fs=5.5, col=GREEN)
txt(57.8, 11.4, "✗ “similar pitch and cadence — the same speaker”", fs=5.5, col=RED_E)
box(57.8, 6.6, 75.4, 9.4, GREEN, "#FFFFFF", lw=0.9, r=0.5)
txt(66.6, 8.0, "words: 82% grounded", fs=5.4, col=GREEN, bold=True, ha="center")
box(77.0, 6.6, 94.4, 9.4, RED_E, "#FFFFFF", lw=0.9, r=0.5)
txt(85.7, 8.0, "voice: 91.5% fabricated", fs=5.4, col=RED_E, bold=True, ha="center")

# ===== footer takeaway (boxless) =====
txt(50.0, 1.4, "hearing the audio induces the fabrication (0.24% → 91.5%)", fs=6.0, col=INK,
    bold=True, ha="right")
txt(51.5, 1.4, "—  the verifier rejects voice claims; the calibrated head decides",
    fs=5.6, col=SUB, ha="left")

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v8")
