#!/usr/bin/env python3
"""DET curves for the verbalizability budget (Fig for sec 5.1).
Named scorers (honest-pitch K=10) <- outputs/verbalizability_vox1o_pitchfix/trial_scores_full_ladder.jsonl
W2V-BERT Full/Residual (K=10)    <- outputs/verbalizability_w2vbert/trial_scores_full_ladder_w2vbert.jsonl
WavLM Full                        <- pitchfix file (S_full_asnorm = WavLM backbone).
Output: paper/icassp/figs/fig_det.{pdf,png}
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ppf_scalar(p):
    # Acklam's inverse normal CDF approximation (|rel err| < 1.15e-9); avoids scipy.
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    import math
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5; r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


class _Norm:
    @staticmethod
    def ppf(x):
        if np.isscalar(x):
            return _ppf_scalar(float(x))
        return np.array([_ppf_scalar(float(v)) for v in np.asarray(x).ravel()]).reshape(np.shape(x))


norm = _Norm()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMED = os.path.join(ROOT, "outputs/verbalizability_vox1o_pitchfix/trial_scores_full_ladder.jsonl")
W2V = os.path.join(ROOT, "outputs/verbalizability_w2vbert/trial_scores_full_ladder_w2vbert.jsonl")
OUT = os.path.join(ROOT, "paper/icassp/figs")
os.makedirs(OUT, exist_ok=True)


def load(path, keys):
    idx, lab, cols = [], [], {k: [] for k in keys}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            idx.append(int(d["trial_index"])); lab.append(int(d["label"]))
            for k in keys:
                cols[k].append(float(d[k]))
    order = np.argsort(np.asarray(idx))
    return np.asarray(lab)[order], {k: np.asarray(v)[order] for k, v in cols.items()}


def det(scores, labels):
    o = np.argsort(-scores)
    y = labels[o]
    tar, non = (y == 1).sum(), (y == 0).sum()
    fnr = 1.0 - np.cumsum(y == 1) / tar
    fpr = np.cumsum(y == 0) / non
    keep = slice(None, None, max(1, len(y) // 4000))
    return fpr[keep], fnr[keep]


lab_n, named = load(NAMED, ["S_T1_asnorm", "S_T12_asnorm", "S_full_asnorm"])
lab_w, w2v = load(W2V, ["S_full_asnorm", "S_resid_asnorm"])
assert (lab_n == lab_w).all()

curves = [
    ("T1 (named traits)", named["S_T1_asnorm"], "#B0B0B0", "-", 1.0),
    ("T1+T2 (all named)", named["S_T12_asnorm"], "#707070", "-", 1.2),
    ("Residual --- W2V-BERT", w2v["S_resid_asnorm"], "#B03030", "--", 1.3),
    ("Full --- WavLM-Base", named["S_full_asnorm"], "#7A98C9", ":", 1.2),
    ("Full --- W2V-BERT", w2v["S_full_asnorm"], "#1E448A", "-", 1.6),
]

P = norm.ppf
fig, ax = plt.subplots(figsize=(3.4, 2.9))
for name, s, c, ls, lw in curves:
    fpr, fnr = det(s, lab_n)
    m = (fpr > 1e-5) & (fnr > 1e-5) & (fpr < 0.6) & (fnr < 0.6)
    ax.plot(P(fpr[m]), P(fnr[m]), ls, color=c, lw=lw, label=name)

ticks = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
tlabels = ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "40"]
for a, setlim in ((ax.xaxis, ax.set_xlim), (ax.yaxis, ax.set_ylim)):
    a.set_ticks([P(t) for t in ticks]); a.set_ticklabels(tlabels)
ax.set_xlim(P(0.001), P(0.55)); ax.set_ylim(P(0.001), P(0.55))
ax.plot([P(1e-4), P(0.6)], [P(1e-4), P(0.6)], color="#DDDDDD", lw=0.6, zorder=0)
ax.set_xlabel("False alarm rate (%)", fontsize=8)
ax.set_ylabel("Miss rate (%)", fontsize=8)
ax.tick_params(labelsize=7)
ax.grid(True, which="both", lw=0.3, color="#E8E8E8")
ax.legend(fontsize=6.4, frameon=False, loc="lower left", handlelength=2.2)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(OUT, "fig_det.pdf"))
fig.savefig(os.path.join(OUT, "fig_det.png"), dpi=300)
print("saved", OUT + "/fig_det.{pdf,png}")
