#!/usr/bin/env python3
"""Render Fig.1 (apparatus) and Fig.2 (dissociation) to PDF+PNG (no LaTeX needed)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.patheffects import withStroke
import os

INKBLUE = "#1E448A"; LLMRED = "#B03030"; OKGREEN = "#1E7846"; INK = "#2D2D2D"
HL = "#FBF3D6"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})


def box(ax, cx, cy, w, h, title, detail="", edge=INK, face="#FFFFFF", dashed=False,
        lw=0.9, tsize=8.2, dsize=6.6, tcolor=INK, dcolor="#444444"):
    x0, y0 = cx - w / 2, cy - h / 2
    p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.1",
                       mutation_scale=1, linewidth=lw, edgecolor=edge, facecolor=face,
                       linestyle=(0, (4, 2)) if dashed else "solid", zorder=3)
    ax.add_patch(p)
    if detail:
        ax.text(cx, cy + h * 0.16, title, ha="center", va="center", fontsize=tsize,
                fontweight="bold", color=tcolor, zorder=4)
        ax.text(cx, cy - h * 0.22, detail, ha="center", va="center", fontsize=dsize,
                color=dcolor, zorder=4, linespacing=1.25)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=tsize,
                fontweight="bold", color=tcolor, zorder=4)


def arrow(ax, p0, p1, color=INK, lw=0.9, head=8, ls="solid"):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=1.5, shrinkB=1.5, mutation_scale=head), zorder=2)


def band(ax, x0, y0, x1, y1, edge=INKBLUE, face="#F0F4FB", label=None):
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                       mutation_scale=1, linewidth=0.8, edgecolor=edge, facecolor=face,
                       alpha=0.55, zorder=0)
    ax.add_patch(p)
    if label:
        ax.text(x0 + 1.5, y1 - 1.2, label, ha="left", va="top", fontsize=6.4,
                color=INKBLUE, fontweight="bold", zorder=1)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight",
                    pad_inches=0.04)
    plt.close(fig)


# ===================== Fig.1 — apparatus =====================
fig, ax = plt.subplots(figsize=(9.6, 5.2))
ax.set_xlim(0, 100); ax.set_ylim(14, 85); ax.set_aspect("equal"); ax.axis("off")
band(ax, 19, 35, 91, 81.5, label="DETERMINISTIC APPARATUS  —  perception lives in the tools")
ax.text(6, 65, "enroll wav", ha="center", va="center", fontsize=7, color=INK)
ax.text(6, 57, "test wav", ha="center", va="center", fontsize=7, color=INK)
bus = (14, 61)
box(ax, 33, 70.5, 24, 10, "T1  traits", "accent · age · gender · pitch", edge=INKBLUE, face="#EAF0FA")
box(ax, 33, 58.5, 24, 10, "T2  phonetics", "VQ$_{25}$  +  F0 dynamics", edge=INKBLUE, face="#EAF0FA")
box(ax, 33, 45.0, 24, 12, "T3  residual", "full emb − named\n(W2V-BERT, all-utts)", edge=INKBLUE, face="#EAF0FA")
box(ax, 60, 58, 16, 19, "Calibrated\nLR fusion", "$w\\approx[.30,.29,\\mathbf{.95}]$", edge=INKBLUE, face="#DCE6F7", lw=1.3)
box(ax, 82, 58, 15, 19, "Verdict", "accept / reject\nlog-LR\ndecisive tier (≈T3)", edge=INK, face="#F4F4F4")
box(ax, 64, 24, 44, 13, "Qwen3-Omni-30B — narrator (audio ON)",
    "narrate tool evidence only:\nno values · no verdict · no perceptual claims",
    edge=LLMRED, face="#FBEAEA", dashed=True, tcolor=LLMRED, tsize=8.0, dsize=6.6)
ax.plot([10, bus[0]], [65, bus[1]], color=INK, lw=0.9, zorder=2)
ax.plot([10, bus[0]], [57, bus[1]], color=INK, lw=0.9, zorder=2)
for ty in (70.5, 58.5, 45.0):
    arrow(ax, bus, (21, ty))
arrow(ax, (45, 70.5), (60, 65.5))
arrow(ax, (45, 58.5), (52, 58))
arrow(ax, (45, 45.0), (60, 50.5))
arrow(ax, (68, 58), (74.5, 58))
arrow(ax, (82, 48.5), (82, 30.6))
ax.text(84.4, 39, "evidence\nobject", ha="left", va="center", fontsize=6.2, color=INK)
save(fig, "fig_apparatus")

# ===================== Fig.2 — dissociation =====================
fig, ax = plt.subplots(figsize=(7.4, 7.6))
ax.set_xlim(0, 100); ax.set_ylim(2, 98); ax.set_aspect("equal"); ax.axis("off")
box(ax, 50, 90, 48, 9, "Reasoner apparatus  (Fig. 1)", "T1/T2/T3 → LR fusion → verdict",
    edge=INKBLUE, face="#EAF0FA")
ax.text(11, 90, "enroll+test\nAUDIO", ha="center", va="center", fontsize=6.6, color=INK)
box(ax, 50, 74, 48, 11, "Qwen3-Omni-30B",
    "System 2: AUDIO ON      System 1: AUDIO OFF (control)",
    edge=LLMRED, face="#FBEAEA", dashed=True, tcolor=LLMRED)
box(ax, 50, 60, 34, 8, "free-text  RATIONALE", "")
box(ax, 27, 45, 36, 9, "Axis A — WHAT  (content)", "parse content claims", edge=OKGREEN, face="#EAF4ED")
box(ax, 73, 45, 36, 9, "Axis B — WHO  (identity)", "parse acoustic-identity claims", edge=LLMRED, face="#FBEAEA")
box(ax, 27, 29.5, 36, 13, "check vs Qwen3-ASR transcripts",
    "4,708 utts (enroll & test)\n⇒ GROUNDED / PARTIAL / HALLUC.\n(− same-source-video confounds)",
    edge=OKGREEN, face="#EDF6F0", tcolor=OKGREEN, dsize=6.3)
box(ax, 73, 29.5, 36, 13, "check vs true label  SAME / DIFF",
    "+ iron-law regex\n⇒ identity-claim rate\nDIFF asserted “match” = confabulated",
    edge=LLMRED, face="#FBECEC", tcolor=LLMRED, dsize=6.3)
box(ax, 50, 11, 94, 12,
    "DISSOCIATION:   P(content grounded) $\\gg$ P(identity correct)   —   “hears WHAT, not WHO”",
    "37,611 trials × 2 arms · Wilson 95% CI · by type {target / hard-NT / other-NT}\n"
    "System 1 (off) ≈0 perceptual   vs   System 2 (on) violates",
    edge=INK, face=HL, lw=1.3, tsize=7.7, dsize=6.4)
arrow(ax, (16, 88), (27, 76))
ax.text(13, 80.5, "audio\n(System 2)", ha="center", va="center", fontsize=6.0, color=INK)
arrow(ax, (50, 85.5), (50, 79.6)); ax.text(51.5, 82.4, "evidence", ha="left", va="center", fontsize=6.0, color=INK)
arrow(ax, (50, 68.4), (50, 64.2))
arrow(ax, (44, 56.2), (30, 49.6))
arrow(ax, (56, 56.2), (70, 49.6))
arrow(ax, (27, 40.4), (27, 36.2))
arrow(ax, (73, 40.4), (73, 36.2))
arrow(ax, (29, 23), (43, 17.2))
arrow(ax, (71, 23), (57, 17.2))
save(fig, "fig_dissociation")

print("WROTE:")
for n in ("fig_apparatus", "fig_dissociation"):
    for e in ("pdf", "png"):
        p = os.path.join(OUT, f"{n}.{e}")
        print(f"  {p}  ({os.path.getsize(p)} bytes)")
