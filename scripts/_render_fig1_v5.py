#!/usr/bin/env python3
"""Fig.1 v5 — NeurIPS-best-paper style: one real trial (13) walks through the figure.
(a) deterministic pipeline with the concrete verdict; (b) the same audio-LLM judged by ear
(real free output: content grounded, identity fabricated); (c) ours: verifier-gated narration
with a concrete forensic report."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper/icassp/figs")

BLUE_E, BLUE_F, BLUE_D = "#2F6BBF", "#E8F0FB", "#1D4E94"
RED_E, RED_F = "#C25450", "#FDF2F1"
GRAY_E, GRAY_F = "#8A8F98", "#F4F5F7"
GREEN, GREEN_F = "#1E8E5A", "#EBF6F0"
INK, SUB, AR = "#1F2937", "#4B5563", "#56607A"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.1, 3.55))
ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

def box(x0, y0, x1, y1, edge=BLUE_E, fill="#FFFFFF", lw=1.1, dashed=False, r=0.8, z=3):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                 boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=lw,
                 ls=(0, (4, 2.2)) if dashed else "solid", zorder=z))

def txt(x, y, s, fs=6.0, col=INK, bold=False, ha="left", va="center", style=None, z=4, ls=1.35):
    ax.text(x, y, s, fontsize=fs, color=col, fontweight="bold" if bold else "normal",
            ha=ha, va=va, style=style or "normal", zorder=z, linespacing=ls)

def arrow(p0, p1, color=AR, lw=1.0, dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7,
                 fc=color, ec=color, lw=lw, ls=(0, (3.5, 2.2)) if dashed else "solid",
                 connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=2, shrinkB=2))

def sigma(cx, cy, rr=1.3):
    ax.add_patch(Circle((cx, cy), rr, fc="#FFFFFF", ec="#9DB8DC", lw=1.0, zorder=3))
    txt(cx, cy, r"$\sigma$", fs=6.6, col=BLUE_D, ha="center", z=4)

# ================= (a) top: deterministic pipeline =================
box(11.0, 32.0, 99.0, 49.2, edge="#C9DAF0", fill="#F4F8FD", lw=0.9, r=1.1, z=0)
txt(12.4, 47.6, "(a)  deterministic: perception in tools, decision in a calibrated LR head",
    fs=6.4, col=BLUE_D, bold=True)

rng = np.random.default_rng(7)
for off, col, lab in ((43.0, BLUE_D, "enrol"), (38.6, "#7A2E2B", "test")):
    t = np.linspace(0, 1, 160)
    env = np.exp(-((t - 0.45) ** 2) / 0.09) + 0.5 * np.exp(-((t - 0.8) ** 2) / 0.02)
    ax.plot(1.8 + t * 6.6, off + env * np.sin(2 * np.pi * 11 * t + rng.uniform(0, 3)) * 1.35,
            color=col, lw=0.7, zorder=3)
    txt(1.6, off + 1.8, lab, fs=4.8, col=col)
txt(5.1, 35.4, "audio pair", fs=5.8, bold=True, ha="center")

tiers = [(42.8, 46.2, "T1 · traits"), (38.3, 41.7, "T2 · phonetic style"), (33.8, 37.2, "T3 · residual")]
for y0, y1, lab in tiers:
    box(13.5, y0, 29.5, y1, lw=1.0)
    txt(21.5, (y0 + y1) / 2, lab, fs=6.4, bold=True, ha="center")
for yc in (44.5, 40.0, 35.5):
    arrow((10.0, 40.0), (13.5, yc))
    arrow((29.5, yc), (32.4, yc))
    sigma(33.8, yc)
    arrow((35.2, yc), (38.5, 40.0 + (yc - 40.0) * 0.25), rad=-0.08 if yc != 40.0 else 0.0)

box(38.5, 36.9, 50.0, 43.1, edge=BLUE_D, fill=BLUE_F, lw=1.3)
txt(44.25, 40.9, "LR fusion  $\\Sigma$", fs=6.8, bold=True, ha="center")
txt(44.25, 38.6, "weight $\\to$ T3", fs=5.2, col=BLUE_D, ha="center", style="italic")

box(54.0, 34.4, 80.5, 45.6, edge=BLUE_D, lw=1.3)
txt(67.25, 43.6, "verdict + trace   (trial 13)", fs=6.6, bold=True, ha="center")
txt(55.5, 40.9, "total log-LR $= -1.48$ $\\Rightarrow$ REJECT", fs=5.8, col=INK)
txt(55.5, 38.6, "decisive tier: T3 residual · strength: weak", fs=5.4, col=SUB)
txt(55.5, 36.3, "✓ correct: id10270 $\\neq$ id10307", fs=5.4, col=GREEN)
arrow((50.0, 40.0), (54.0, 40.0), lw=1.2)

box(84.0, 36.6, 98.0, 45.4, edge="#C9DAF0", fill="#FFFFFF", lw=0.9)
txt(91.0, 43.4, "budget (37,611 trials)", fs=5.2, col=BLUE_D, bold=True, ha="center")
txt(85.2, 41.0, "named evidence  ~19% EER", fs=5.2, col=SUB)
txt(85.2, 38.8, "residual / full   2% / 0.23%", fs=5.2, col=SUB)
arrow((80.5, 41.0), (84.0, 41.0), lw=0.9)

# ================= (b) bottom-left: LLM by ear =================
box(1.5, 1.2, 48.5, 29.8, edge="#EDCFCD", fill=RED_F, lw=0.9, r=1.1, z=0)
txt(2.9, 28.2, "(b)  the same audio-LLM, judging by ear", fs=6.4, col=RED_E, bold=True)

box(3.5, 19.6, 46.5, 26.6, edge=GRAY_E, fill="#FFFFFF", lw=0.9)
txt(4.7, 25.2, "ASR ground truth (Qwen3-ASR)", fs=5.2, col=SUB, bold=True)
txt(4.7, 23.0, "enrol: “Specifically requested by Lady Bird and President Johnson.”", fs=5.3, col=INK, style="italic")
txt(4.7, 20.9, "test:  “It’s not easy being the president … immigration reform …”", fs=5.3, col=INK, style="italic")

box(3.5, 6.8, 46.5, 18.4, edge=RED_E, lw=1.1, dashed=True)
txt(4.7, 17.0, "LLM free output", fs=5.4, col=RED_E, bold=True)
txt(4.7, 14.7, "“… Lady Bird and President Johnson …”", fs=5.3, col=INK, style="italic")
txt(45.4, 14.7, "✓ WHAT: in transcript", fs=5.2, col=GREEN, ha="right", bold=True)
txt(4.7, 11.6, "“similar vocal pitch and cadence, suggesting", fs=5.3, col=INK, style="italic")
txt(4.7, 9.9, "  the same speaker”", fs=5.3, col=INK, style="italic")
txt(45.4, 10.8, "✗ WHO: fabricated —\nspeakers differ", fs=5.2, col=RED_E, ha="right", bold=True)
txt(4.7, 7.7, "it almost never volunteers that two voices differ", fs=4.9, col=SUB, style="italic")

box(3.5, 2.4, 24.0, 5.6, edge=GREEN, fill=GREEN_F, lw=0.9)
txt(13.75, 4.0, "content grounded: 82.0%", fs=5.4, col=GREEN, bold=True, ha="center")
box(26.0, 2.4, 46.5, 5.6, edge=RED_E, fill="#FFFFFF", lw=0.9)
txt(36.25, 4.0, "identity fabricated: 91.5%", fs=5.4, col=RED_E, bold=True, ha="center")

# ================= (c) bottom-right: verifier-gated narration =================
box(51.5, 1.2, 99.0, 29.8, edge="#CFE3D8", fill="#F4FAF7", lw=0.9, r=1.1, z=0)
txt(52.9, 28.2, "(c)  ours: the LLM narrates the trace, behind a verifier", fs=6.4, col=GREEN, bold=True)

box(53.5, 22.4, 97.0, 26.6, edge=GRAY_E, fill=GRAY_F, lw=1.0)
txt(55.0, 24.5, "verifier:", fs=5.6, col=INK, bold=True)
txt(61.5, 24.5, "✓ verdict = head  ✓ numbers = tools  ✓ no percepts  ✓ LR, not posterior",
    fs=5.0, col=GREEN)

box(53.5, 6.8, 97.0, 21.2, edge=GRAY_E, lw=1.1)
ax.add_patch(FancyBboxPatch((92.6, 17.6), 3.0, 2.6, boxstyle="round,pad=0,rounding_size=0.15",
             fc="#FFFFFF", ec=SUB, lw=0.7, zorder=4))
for ly in (18.2, 18.9, 19.6):
    ax.plot([93.2, 94.9], [ly, ly], color=SUB, lw=0.5, zorder=5)
txt(55.0, 19.4, "FORENSIC REPORT  —  trial 13", fs=5.6, col=INK, bold=True)
txt(55.0, 17.0, "verdict: reject · total log-LR $-1.48$ · decisive tier: T3 (residual)", fs=5.3, col=INK)
txt(55.0, 14.4, "“the acoustic evidence is $\\approx 4\\times$ more likely if the recordings come", fs=5.3, col=INK, style="italic")
txt(55.0, 12.6, "  from different speakers; the named traits were not decisive.”", fs=5.3, col=INK, style="italic")
txt(55.0, 10.2, "nearest residual exemplar cited · no claim about what was heard", fs=4.9, col=SUB, style="italic")
txt(55.0, 8.2, "reported as a likelihood ratio of the evidence, not a posterior", fs=4.9, col=SUB, style="italic")

box(53.5, 2.4, 74.0, 5.6, edge=GREEN, fill=GREEN_F, lw=0.9)
txt(63.75, 4.0, "verdict faithful: 99.6%", fs=5.4, col=GREEN, bold=True, ha="center")
box(76.0, 2.4, 97.0, 5.6, edge=GREEN, fill="#FFFFFF", lw=0.9)
txt(86.5, 4.0, "numbers faithful: 94.3%", fs=5.4, col=GREEN, bold=True, ha="center")

# ================= cross-panel wiring =================
ax.plot([5.1, 5.1], [34.2, 30.6], color=RED_E, lw=1.0, ls=(0, (3.5, 2.2)), zorder=2)
arrow((5.1, 31.4), (5.1, 29.9), color=RED_E, dashed=True)
txt(6.0, 31.8, "audio", fs=5.0, col=RED_E)
ax.plot([67.25, 67.25], [34.4, 30.6], color=AR, lw=1.0, zorder=2)
arrow((67.25, 31.6), (67.25, 29.9), color=AR)
txt(68.2, 31.8, "structured evidence", fs=5.0, col=AR)

fig.savefig(os.path.join(OUT, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig1_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved fig1 v5")
