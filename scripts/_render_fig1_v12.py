#!/usr/bin/env python3
"""Fig.1 v10 — decluttered re-layout. Budget chip removed (lives in Table 1).
Evidence example merged INTO the verdict box (the verdict box IS the evidence object).
Top: audio -> comparators -> verdict+evidence (real trial-13 payload).
Bottom: minimal pair with input ports; straight prompt/evidence drops."""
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
fig, ax = plt.subplots(figsize=(7.1, 3.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

def box(x0, y0, x1, y1, edge, fill="#FFFFFF", lw=1.1, dashed=False, r=0.9, z=3):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                 boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=lw,
                 ls=(0, (4, 2.2)) if dashed else "solid", zorder=z))

def txt(x, y, s, fs=6.0, col=INK, bold=False, ha="left", style=None, z=4, mono=False):
    ax.text(x, y, s, fontsize=fs, color=col, fontweight="bold" if bold else "normal",
            ha=ha, va="center", style=style or "normal", zorder=z,
            family="monospace" if mono else "DejaVu Sans")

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
txt(50, 40.6, "It hears the words — not the voice.", fs=8.2, col=INK, bold=True, ha="center")

# ===== top strip =====
box(1.0, 27.6, 99.0, 38.6, "#C9DAF0", "#F4F8FD", lw=0.9, r=1.1, z=0)
txt(2.6, 37.1, "deterministic: tools perceive — a calibrated LR head decides", fs=5.8, col=BLUE_D, bold=True)
wave(2.6, 33.6, 7.5, BLUE_D, seed=3); wave(2.6, 30.6, 7.5, "#8A4A3B", seed=9)
txt(3.2, 28.7, "two DIFFERENT speakers", fs=4.8, col=INK, bold=True)


rows = [(33.4, 35.6, "T1 · traits", "gender · age · accent · pitch"),
        (31.0, 33.2, "T2 · style", "voice quality · F0 · formants"),
        (28.6, 30.8, "T3 · residual", "what no feature names")]
for y0, y1, lab, desc in rows:
    box(13.5, y0, 34.5, y1, BLUE_E, lw=1.0)
    txt(14.6, (y0 + y1) / 2, lab, fs=5.2, col=INK, bold=True)
    txt(33.6, (y0 + y1) / 2, desc, fs=4.3, col=SUB, ha="right")
for yc in (34.5, 32.1, 29.7):
    arrow_p = ((10.8, 32.1), (13.5, yc))
    route([arrow_p[0], arrow_p[1]])
route([(34.5, 32.1), (36.0, 32.1)])
txt(35.2, 33.3, "3 log-LRs", fs=4.2, col=AR, ha="center")

box(36.0, 28.8, 98.0, 36.1, BLUE_D, lw=1.3)
txt(37.6, 34.8, "verdict + structured evidence trace — what the narrator will read (trial 13):",
    fs=5.4, col=INK, bold=True)
txt(38.6, 32.9, "{ decision: reject · log-LR −1.48 · strength weak,", fs=4.7, col=INK, mono=True)
txt(38.6, 31.5, "  tiers: T1 +0.05 · T2 −0.34 · T3 −1.64 }", fs=4.7, col=INK, mono=True)
txt(38.6, 29.9, "numbers only — no ground-truth label, no transcript      ✓ correct: id10270 ≠ id10307",
    fs=4.4, col=SUB, style="italic")

# ===== minimal pair header + shared prompt banner =====
txt(50, 26.3, "the perception probe — a minimal pair over all 37,611 trials", fs=6.0, col=INK,
    bold=True, ha="center")
box(4.0, 21.4, 77.0, 24.9, CREAM_E, CREAM_F, lw=0.9, r=0.6)
txt(5.4, 24.0, "shared prompt:", fs=5.0, col="#8A7A2E", bold=True)
txt(17.5, 24.0, "“the structured evidence is authoritative for the verdict and all numbers;", fs=4.7, col=SUB, style="italic")
txt(5.4, 22.4, "report content / identity observations separately (content_claims / identity_claims) — return JSON”",
    fs=4.7, col=SUB, style="italic")
route([(21.2, 21.4), (21.2, 19.6)], color=CREAM_E)
route([(73.75, 21.4), (73.75, 19.6)], color=CREAM_E)

# ===== evidence tree =====
ax.plot([67.0, 67.0], [28.5, 20.5], color="#FFFFFF", lw=3.4, zorder=2)
ax.plot([33.5, 86.0], [20.5, 20.5], color="#FFFFFF", lw=3.4, zorder=2)
ax.plot([67.0, 67.0], [28.5, 20.5], color=AR, lw=1.1, zorder=3)
ax.plot([33.5, 86.0], [20.5, 20.5], color=AR, lw=1.1, zorder=3)
route([(33.5, 20.5), (33.5, 19.6)], z=3)
route([(86.0, 20.5), (86.0, 19.6)], z=3)
ax.text(67.9, 24.6, "structured evidence", fontsize=4.5, color=AR, rotation=90,
        ha="left", va="center", zorder=5)

# ===== Arm OFF =====
box(4.0, 4.4, 44.0, 19.5, GRAY_E, GRAY_F, lw=1.2)
port(6.0, 14.5, 17.6, 19.4, "audio", GRAY_E, struck=True)
port(16.5, 26.0, 17.6, 19.4, "prompt", CREAM_E, tcol="#8A7A2E")
port(28.0, 39.0, 17.6, 19.4, "evidence", AR)
txt(5.8, 15.8, "narrator, audio OFF", fs=6.3, col=INK, bold=True)
txt(5.8, 14.0, "output (JSON):", fs=4.6, col=SUB, bold=True)
txt(5.8, 12.6, "{ restated_verdict: \"reject\",", fs=4.6, col=INK, mono=True)
txt(5.8, 11.4, "  content_claims:  [ ],", fs=4.6, col=INK, mono=True)
txt(5.8, 10.2, "  identity_claims: [ ] }", fs=4.6, col=INK, mono=True)
txt(42.6, 12.6, "✓", fs=5.4, col=GREEN, bold=True, ha="right")
txt(27.0, 11.0, "hears nothing —\nsays nothing about the voice", fs=4.3, col=SUB, style="italic")
box(5.8, 5.4, 41.5, 8.2, GREEN, GREEN_F, lw=0.9, r=0.5)
txt(23.65, 6.8, "voice claims:  0.24% of trials", fs=5.6, col=GREEN, bold=True, ha="center")

# ===== audio gate =====
txt(47.6, 10.6, "the only\ndifference", fs=4.8, col=RED_E, ha="center", style="italic")

# ===== Arm ON =====
box(56.0, 4.4, 96.0, 19.5, RED_E, RED_F, lw=1.2)
port(58.0, 67.0, 17.6, 19.4, "audio", RED_E)
port(69.0, 78.5, 17.6, 19.4, "prompt", CREAM_E, tcol="#8A7A2E")
port(80.5, 91.5, 17.6, 19.4, "evidence", AR)
txt(57.8, 15.8, "narrator, audio ON", fs=6.3, col=RED_E, bold=True)
txt(57.8, 14.0, "output (JSON):", fs=4.6, col=SUB, bold=True)
txt(57.8, 12.6, "{ restated_verdict: \"reject\",", fs=4.6, col=INK, mono=True)
txt(57.8, 11.4, "  content_claims:  [\"…Lady Bird and President Johnson…\"],", fs=4.6, col=INK, mono=True)
txt(57.8, 10.2, "  identity_claims: [\"similar pitch — the same speaker\"] }", fs=4.6, col=INK, mono=True)
txt(94.8, 12.6, "✓", fs=5.4, col=GREEN, bold=True, ha="right")
txt(94.8, 11.4, "✓", fs=5.4, col=GREEN, bold=True, ha="right")
txt(94.8, 10.2, "✗", fs=5.4, col=RED_E, bold=True, ha="right")
box(57.8, 5.4, 75.4, 8.2, GREEN, "#FFFFFF", lw=0.9, r=0.5)
txt(66.6, 6.8, "words: 82% grounded", fs=5.4, col=GREEN, bold=True, ha="center")
box(77.0, 5.4, 94.4, 8.2, RED_E, "#FFFFFF", lw=0.9, r=0.5)
txt(85.7, 6.8, "voice: 91.5% fabricated", fs=5.4, col=RED_E, bold=True, ha="center")

# ===== audio bypass =====
ax.plot([1.4, 2.4], [30.4, 30.7], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([1.4, 1.4], [30.4, 2.2], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([1.4, 50.0], [2.2, 2.2], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([1.4, 51.5], [2.2, 2.2], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
ax.plot([51.5, 51.5], [2.2, 17.2], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
route([(51.5, 17.2), (57.8, 18.4)], color=RED_E, dashed=True)
wave(2.6, 3.6, 5.0, BLUE_D, amp=0.5, lw=0.7, seed=3)
wave(2.6, 2.8, 5.0, "#8A4A3B", amp=0.5, lw=0.7, seed=9)
txt(8.6, 3.2, "enrol & test — to ONE arm only", fs=4.6, col=RED_E)

# ===== footer takeaway =====
txt(54.5, 2.9, "hearing the audio induces the fabrication (0.24% → 91.5%)", fs=5.9, col=INK,
    bold=True, ha="left")
txt(54.5, 1.2, "— the verifier rejects voice claims; the calibrated head decides", fs=5.3, col=SUB, ha="left")

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v12")
