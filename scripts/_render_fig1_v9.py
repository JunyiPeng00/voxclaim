#!/usr/bin/env python3
"""Fig.1 v9 — explicit LLM input structure. Each arm shows an input-port row:
[prompt][evidence][audio]; the shared prompt banner quotes the actual instruction;
evidence tree feeds both arms; audio bypass feeds only the ON arm (gate beside ports)."""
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
CREAM_E, CREAM_F = "#C9B458", "#FCF8E8"
INK, SUB, AR = "#1F2937", "#4B5563", "#56607A"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.1, 3.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

def box(x0, y0, x1, y1, edge, fill="#FFFFFF", lw=1.1, dashed=False, r=0.9, z=3):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                 boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=lw,
                 ls=(0, (4, 2.2)) if dashed else "solid", zorder=z))

def txt(x, y, s, fs=6.0, col=INK, bold=False, ha="left", style=None, z=4):
    ax.text(x, y, s, fontsize=fs, color=col, fontweight="bold" if bold else "normal",
            ha=ha, va="center", style=style or "normal", zorder=z)

def arrowhead(p0, p1, color, lw=1.1, dashed=False, z=2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7.5,
                 fc=color, ec=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
                 zorder=z, shrinkA=0, shrinkB=0))

def route(pts, color=AR, lw=1.1, dashed=False, z=2):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
            solid_capstyle="round", zorder=z)
    arrowhead(pts[-2], pts[-1], color, lw, dashed, z=z)

def wave(x, y, w, col, amp=1.3, lw=0.8, seed=3):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 140)
    env = np.exp(-((t - 0.45) ** 2) / 0.09) + 0.5 * np.exp(-((t - 0.8) ** 2) / 0.02)
    ax.plot(x + t * w, y + env * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 3)) * amp,
            color=col, lw=lw, zorder=4)

def port(x0, x1, y0, y1, label, edge, struck=False, fs=4.9, tcol=None):
    box(x0, y0, x1, y1, edge, "#FFFFFF", lw=0.9, r=0.45, z=5)
    txt((x0 + x1) / 2, (y0 + y1) / 2, label, fs=fs, col=tcol or edge, bold=True, ha="center", z=6)
    if struck:
        ax.plot([x0 + 0.7, x1 - 0.7], [y0 + 0.25, y1 - 0.25], color=RED_E, lw=1.0, zorder=7)

# ===== headline =====
txt(50, 42.4, "It hears the words — not the voice.", fs=8.2, col=INK, bold=True, ha="center")

# ===== top strip: deterministic system =====
box(1.0, 29.4, 99.0, 40.4, "#C9DAF0", "#F4F8FD", lw=0.9, r=1.1, z=0)
txt(2.6, 38.9, "deterministic system: perception in tools, decision in a calibrated LR head",
    fs=5.8, col=BLUE_D, bold=True)
wave(2.6, 35.6, 7.5, BLUE_D, seed=3); wave(2.6, 32.6, 7.5, "#8A4A3B", seed=9)
txt(3.2, 30.6, "two DIFFERENT speakers", fs=4.8, col=INK, bold=True)
route([(10.8, 34.2), (14.0, 34.2)])
box(14.0, 31.1, 30.0, 37.3, BLUE_E)
txt(22.0, 35.8, "comparators T1·T2·T3", fs=5.7, col=INK, bold=True, ha="center")
txt(22.0, 33.8, "traits · style · residual", fs=4.9, col=SUB, ha="center")
txt(22.0, 32.1, "each $\\to$ calibrated log-LR", fs=4.9, col=SUB, ha="center")
box(33.0, 31.1, 62.0, 37.3, "#C9DAF0")
txt(34.4, 36.0, "named", fs=4.9, col=SUB)
ax.add_patch(FancyBboxPatch((41.5, 35.3), 14.5, 1.3, boxstyle="round,pad=0,rounding_size=0.35",
             fc="#B9CCE6", ec="none", zorder=4))
txt(56.8, 36.0, "≈19% EER", fs=4.8, col=SUB)
txt(34.4, 33.4, "residual", fs=4.9, col=BLUE_D, bold=True)
ax.add_patch(FancyBboxPatch((41.5, 32.7), 0.4, 1.3, boxstyle="round,pad=0,rounding_size=0.2",
             fc=BLUE_D, ec="none", zorder=4))
txt(42.8, 33.4, "0.23% EER — carries the decision", fs=4.8, col=BLUE_D, bold=True)
txt(47.5, 31.8, "the verbalizability budget", fs=4.5, col=SUB, ha="center", style="italic")
route([(30.0, 34.2), (33.0, 34.2)])
box(65.0, 31.1, 98.0, 37.3, BLUE_D, lw=1.3)
txt(81.5, 35.8, "verdict + structured evidence trace", fs=5.7, col=INK, bold=True, ha="center")
txt(81.5, 33.6, "log-LR $=-1.48$ $\\Rightarrow$ DIFFERENT  ✓ correct", fs=5.4, col=GREEN, ha="center")
txt(81.5, 32.0, "decisive tier: T3 residual", fs=4.7, col=SUB, ha="center")
route([(62.0, 34.2), (65.0, 34.2)])

# ===== header + shared prompt banner =====
txt(55, 28.4, "the perception probe — a minimal pair over all 37,611 trials", fs=6.0, col=INK,
    bold=True, ha="center")
box(27.0, 23.2, 77.0, 26.8, CREAM_E, CREAM_F, lw=0.9, r=0.6)
txt(28.4, 25.9, "shared prompt:", fs=5.0, col="#8A7A2E", bold=True)
txt(40.5, 25.9, "“evidence is authoritative for the verdict and all numbers;", fs=4.7, col=SUB, style="italic")
txt(28.4, 24.2, "report content / identity observations separately (content_claims / identity_claims) — return JSON”",
    fs=4.7, col=SUB, style="italic")
route([(30.5, 23.2), (21.5, 21.5)], color=CREAM_E)
route([(73.75, 23.2), (73.75, 21.4)], color=CREAM_E)

# ===== evidence example card (real trial-13 payload) =====
box(2.0, 22.6, 25.8, 28.4, AR, "#FFFFFF", lw=0.9, r=0.5)
txt(3.2, 27.5, "the evidence object (trial 13)", fs=4.8, col=AR, bold=True)
for yy, line in ((26.4, "{ decision: reject · log-LR −1.48 · weak,"),
                 (25.3, "  tiers: T1 +0.05 · T2 −0.34 · T3 −1.64,"),
                 (24.2, "  T3 resid −2.78 · exemplars: id08512 /"),
                 (23.6, "  id05524 }")):
    ax.text(3.2, yy, line, fontsize=4.3, color=INK, family="monospace", va="center", zorder=4)
txt(3.2, 22.95, "numbers only — no ground-truth label, no transcript", fs=4.0, col=SUB, style="italic")
ax.plot([24.0, 33.5], [22.75, 22.35], color=AR, lw=0.7, ls=(0, (1.5, 1.5)), zorder=2)

# ===== evidence tree (white casing so it hops over the prompt arrow at x63) =====
ax.plot([81.5, 81.5], [31.1, 22.3], color="#FFFFFF", lw=3.4, zorder=2)
ax.plot([33.5, 86.0], [22.3, 22.3], color="#FFFFFF", lw=3.4, zorder=2)
ax.plot([81.5, 81.5], [31.1, 22.3], color=AR, lw=1.1, zorder=3)
ax.plot([33.5, 86.0], [22.3, 22.3], color=AR, lw=1.1, zorder=3)
route([(33.5, 22.3), (33.5, 21.4)], z=3)
route([(86.0, 22.3), (86.0, 21.4)], z=3)
ax.text(82.6, 26.7, "structured evidence", fontsize=4.5, color=AR, rotation=90,
        ha="left", va="center", zorder=5)

# ===== Arm OFF =====
box(4.0, 5.0, 44.0, 21.3, GRAY_E, GRAY_F, lw=1.2)
port(6.0, 14.5, 19.4, 21.2, "audio", GRAY_E, struck=True)
port(16.5, 26.0, 19.4, 21.2, "prompt", CREAM_E, tcol="#8A7A2E")
port(28.0, 39.0, 19.4, 21.2, "evidence", AR)
txt(5.8, 17.3, "narrator, audio OFF", fs=6.3, col=INK, bold=True)
txt(5.8, 13.6, "“verdict: reject — decisive tier T3”", fs=5.6, col=INK, style="italic")
txt(5.8, 11.5, "restated faithfully · silent about the voice", fs=5.0, col=SUB)
box(5.8, 6.2, 41.5, 9.0, GREEN, GREEN_F, lw=0.9, r=0.5)
txt(23.65, 7.6, "voice claims:  0.24% of trials", fs=5.6, col=GREEN, bold=True, ha="center")

# ===== audio gate beside the ON port row =====
box(46.4, 15.4, 53.6, 21.0, RED_E, "#FFFFFF", lw=1.1, dashed=True, r=0.7)
wave(47.3, 18.8, 5.6, RED_E, amp=0.85, lw=0.8)
txt(50.0, 16.6, "+ audio", fs=5.4, col=RED_E, bold=True, ha="center")
txt(50.0, 13.7, "the only difference", fs=4.8, col=RED_E, ha="center", style="italic")
route([(53.6, 19.4), (57.8, 20.3)], color=RED_E, dashed=True)

# ===== Arm ON =====
box(56.0, 5.0, 96.0, 21.3, RED_E, RED_F, lw=1.2)
port(58.0, 67.0, 19.4, 21.2, "audio", RED_E)
port(69.0, 78.5, 19.4, 21.2, "prompt", CREAM_E, tcol="#8A7A2E")
port(80.5, 91.5, 19.4, 21.2, "evidence", AR)
txt(57.8, 17.3, "narrator, audio ON", fs=6.3, col=RED_E, bold=True)
txt(57.8, 13.8, "✓ “… Lady Bird and President Johnson …”", fs=5.5, col=GREEN)
txt(57.8, 11.7, "✗ “similar pitch and cadence — the same speaker”", fs=5.5, col=RED_E)
box(57.8, 6.2, 75.4, 9.0, GREEN, "#FFFFFF", lw=0.9, r=0.5)
txt(66.6, 7.6, "words: 82% grounded", fs=5.4, col=GREEN, bold=True, ha="center")
box(77.0, 6.2, 94.4, 9.0, RED_E, "#FFFFFF", lw=0.9, r=0.5)
txt(85.7, 7.6, "voice: 91.5% fabricated", fs=5.4, col=RED_E, bold=True, ha="center")

# ===== audio bypass from source =====
ax.plot([1.4, 2.4], [32.0, 32.3], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([1.4, 1.4], [32.0, 2.6], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([1.4, 50.0], [2.6, 2.6], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
route([(50.0, 2.6), (50.0, 15.4)], color=RED_E, dashed=True)
txt(26.0, 1.6, "audio — to ONE arm only", fs=4.8, col=RED_E, ha="center")

# ===== footer takeaway =====
txt(54.5, 3.4, "hearing the audio induces the fabrication (0.24% → 91.5%)", fs=5.9, col=INK,
    bold=True, ha="left")
txt(54.5, 1.7, "— the verifier rejects voice claims; the calibrated head decides", fs=5.3, col=SUB, ha="left")

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v9")
