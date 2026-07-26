import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/scratch/project_465002316/junyi/spkreasoner"
FINAL = ROOT + "/outputs/encoder_probe_final"
MARGIN = ROOT + "/outputs/encoder_probe_margin"
OEH = ROOT + "/outputs/encoder_probe_oeh"
OUT = OEH
os.makedirs(OUT, exist_ok=True)

ENCS = ["qwen3_omni","kimi_audio","salmonn","audio_flamingo_3","mimo_audio","qwen2_audio"]
PRETTY = {"qwen3_omni":"Qwen3-Omni","kimi_audio":"Kimi-Audio","salmonn":"SALMONN",
          "audio_flamingo_3":"Audio-Flamingo-3","mimo_audio":"MiMo-Audio","qwen2_audio":"Qwen2-Audio"}

def load(p):
    return json.load(open(p)) if os.path.exists(p) else None

summ = load(OEH + "/oeh_metrics_summary.json")
ENCSUMM = summ.get("encoders", {}) if summ else {}

def oeh_cell(enc, split):
    d = ENCSUMM.get(enc, {}).get(split)
    if d and "asnorm" in d:
        return d["asnorm"]["eer_percent"]
    return None

def margin_eer(enc):
    d = load(MARGIN + "/" + enc + "/runs/" + enc + "/phase2_metrics.json")
    return d["asnorm"]["eer_percent"] if d else None

def nlayers(enc):
    d = load(FINAL + "/" + enc + "/runs/" + enc + "/phase2_metrics.json")
    lw = (d or {}).get("layer_weights") or {}
    return max(1, len(lw.get("weights_k", [])))

def fmt(x):
    return ("%.2f" % x) if isinstance(x, (int, float)) else "--"

rows = []
for e in ENCS:
    rows.append((e, oeh_cell(e,"vox1o"), oeh_cell(e,"vox1e"), oeh_cell(e,"vox1h"), margin_eer(e), nlayers(e)))

md = ["# E5 encoder-probe results (AS-Norm top-300, vox2 K=10 cohort)\n",
      "| Encoder | layers | O EER% | E EER% | H EER% | s32/m0.2 O EER% |",
      "|---|---|---|---|---|---|"]
tex = [r"\begin{tabular}{lccccc}", r"\toprule",
       r"Audio-LLM encoder & \#L & O & E & H & O$_{\mathrm{std}}$ \\", r"\midrule"]
for e,O,E,H,M,nl in rows:
    md.append("| %s | %d | %s | %s | %s | %s |" % (PRETTY[e], nl, fmt(O), fmt(E), fmt(H), fmt(M)))
    tex.append("%s & %d & %s & %s & %s & %s \\\\" % (PRETTY[e], nl, fmt(O), fmt(E), fmt(H), fmt(M)))
tex += [r"\bottomrule", r"\end{tabular}"]
md.append("\nRef (fine-tuned full SV system): W2V-BERT-2.0+MHFA 0.23 / WavLM-Base+MHFA 1.165. chance=50.")
open(OUT+"/e5_results_table.md","w").write("\n".join(md))
open(OUT+"/e5_results_table.tex","w").write("\n".join(tex))
print("\n".join(md))
print("\n--- LaTeX ---\n" + "\n".join(tex))

# ---- per-layer normalized weight viz ----
multi = []
for e in ENCS:
    d = load(FINAL + "/" + e + "/runs/" + e + "/phase2_metrics.json")
    lw = (d or {}).get("layer_weights")
    if lw and len(lw.get("weights_k", [])) > 1:
        wk = np.array(lw["weights_k"]); wv = np.array(lw["weights_v"]); wm = 0.5*(wk+wv)
        multi.append((e, wm))

eer_o = {r[0]: r[1] for r in rows}
fig, ax = plt.subplots(figsize=(7.2,4.2))
colors = {"qwen3_omni":"#1f77b4","qwen2_audio":"#d62728","audio_flamingo_3":"#2ca02c","salmonn":"#9467bd"}
ymax = max(float(wm.max()) for _,wm in multi)
for e, wm in multi:
    n = len(wm); x = np.arange(n)/(n-1.0)
    ax.plot(x, wm, marker="o", ms=3, lw=1.9, color=colors.get(e,"#555"),
            label="%s  (O EER %.1f%%)" % (PRETTY[e], eer_o[e]))
ax.axvline(1.0, ls="--", c="k", lw=1, alpha=.6)
ax.annotate("layer fed to the LLM\n(decoder interface)", xy=(1.0, ymax*0.9),
            xytext=(0.55, ymax*1.0), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
ax.axhline(1/33.0, ls=":", c="gray", lw=.8, alpha=.7)
ax.text(0.01, 1/33.0*1.15, "uniform", fontsize=7, c="gray")
ax.set_xlabel("relative encoder depth   (0 = input-side  ->  1 = last layer / LLM interface)")
ax.set_ylabel("normalized MHFA layer weight")
ax.set_title("Where speaker identity lives vs. where the LLM reads")
ax.set_ylim(0, ymax*1.12)
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT+"/layer_weight_profile.png", dpi=160)
print("\nsaved " + OUT + "/layer_weight_profile.png")

print("\nlast-layer (LLM interface) weight vs peak:")
for e, wm in multi:
    n = len(wm); pk = int(np.argmax(wm))
    print("  %-18s last=%.3f (uniform=%.3f) | peak L%d (%.3f) | O EER %.2f"
          % (PRETTY[e], wm[-1], 1.0/n, pk, wm[pk], eer_o[e]))
