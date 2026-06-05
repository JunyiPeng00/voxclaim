# ICASSP "Speaker Reasoner" — Related-Work Positioning & Contribution

> Orchestrator-produced positioning for the ICASSP paper (verbalizability 底座 + System 2 Speaker Reasoner).
> Source-grounded via web search 2026-06-05. **All citations are landmarks — verify DOIs at drafting (IRON RULE).**
> Closest-prior threats flagged. Use this to draft Intro + Related Work + the "novelty" paragraph.

---

## 0. One-line framing

We quantify, on a canonical SV benchmark with operationally-calibrated metrics, how much of a speaker's
**verification discriminability** is *verbalizable* (nameable demographic + forensic-phonetic attributes) vs an
*un-nameable residual* — finding the residual carries verification while named+phonetic evidence is near-chance
at the operating point — and we build a **Speaker Reasoner**: an audio-LLM that orchestrates per-tier calibrated
likelihood-ratio comparators (perception stays in tools, graded decision from a calibrated fusion head) and emits
faithfulness-verified forensic traces with residual exemplars.

## 1. Two contributions

- **C1 — Verbalizability / verifiability-budget decomposition (the 底座, final).**
  First to quantify on a standard SV benchmark (VoxCeleb1-O, SV-full + AS-Norm) with **operational calibrated
  metrics (EER / minDCF / Cllr)** the split between *verbalizable* speaker discriminability and an *un-nameable
  residual*. Result: nameable demographic attributes (gender/age/accent/multitool-pitch) + forensic phonetic
  style (voice-quality-25 + robust F0 + LTF) reach only ~18% EER and are **near-chance at the operating point**
  (minDCF≈0.99, Cllr≈0.57); the full embedding reaches 1.16% EER; the residual (embedding orthogonal to named
  directions) alone reaches 4.59% EER. Forensic due-diligence: a 3-system consensus pitch rules out an
  octave-error artifact; adding the field's most reliable long-term spectral features (LTF/LTAS) improves T2 by
  <1pp EER and explains only R²=2.5% of the residual.

- **C2 — Speaker Reasoner (System 2), the ICASSP method.**
  An audio-LLM that **orchestrates** per-tier calibrated-LR comparators (compare_T1 categorical / compare_T2
  phonetic-style / compare_T3 residual-cosine+nearest-exemplar), **reading the audio only to decide what to
  compare / cross-examine / when to stop** — perception authority stays with the calibrated tools, the graded
  same/different verdict comes from a **calibrated LR fusion head**, and a **faithfulness verifier** (verify_trace)
  checks the decision is consistent with the per-tier LRs. The trace explains *which tier (usually the residual)
  made the call* and shows the nearest residual exemplar. Operationalizes the forensic LR paradigm with an LLM
  that "hears but does not decide." It does **not** beat the dual-encoder (3-tier fusion ≈ full embedding 1.16%);
  the contribution is interpretability + calibration + verifiable reasoning.

## 2. Closest prior work (must cite + differentiate)

| Closest prior | What it does | How we differ |
|---|---|---|
| **Residual Information in Deep Speaker Embeddings** (arXiv 2302.02742) | Probes show embeddings retain nuisance factors (duration, SNR, linguistic content, recording condition) → not disentangled | A *nuisance-leakage probe*. We instead measure the **verification-discriminability budget** (named vs residual) on the **SV task** with **calibrated LR/Cllr**, plus forensic due-diligence. Different question, different metric. |
| **ExPO** (ma2025expo, IEEE SPL 2025) — explainable/phonetic-interpretable SV | Adds phonetic interpretability to SV | **Closest method neighbor — cite explicitly + one-line contrast.** We add the **LR-fusion reasoner + audio-LLM orchestration + verbalizability budget + faithfulness verification + residual exemplars**; ExPO has none of these. (⚠ the prior "PhiNet, arXiv 2604.01590" cite here was FABRICATED — purged 2026-06-05.) |
| **Audio-Maestro** (2510.11454) / **SpeakerSleuth** (2601.04029) | Tool-augmented LALM reasoning / LALMs as speaker-consistency judges | Their LALMs **perceive + decide**. Our reasoner keeps **perception in calibrated tools, decision in a calibrated head**; the LLM only orchestrates — directly addressing the known "LALM black-box, weak at low-level acoustics" finding. |

## 3. Domain landmarks to cite (verify DOIs at drafting)

1. **Forensic LR / calibration**: Gonzalez-Rodriguez et al., "Robust estimation/interpretation/assessment of LR in
   forensic speaker recognition" (Comput. Speech Lang. 2007, S0885230805000513); Brümmer & du Preez — **Cllr** +
   logistic-regression calibration/fusion (tutorial arXiv 2104.08846); Morrison; Rose 2002; Drygajlo / ENFSI
   guidelines. → C2's calibrated LR-fusion head sits directly on this line.
2. **Interpretable/explainable SV**: ExPO (above); score-calibration→LLR interpretability. → our edge =
   faithfulness-verified trace + residual exemplars + verbalizability welding.
3. **Probing speaker embeddings**: Wang/Povey 2019 "probing the information encoded in x-vectors";
   "Explaining Speaker and Spoof Embeddings via Probing" (2412.18191); "Probing Speaker-specific Features"
   (2501.05310); "Demographic Attributes Prediction from WavLM" (2502.12007). Key facts to cite: gender ~linear
   99.8%, age MAE~4.9yr diffuse, accent weak/nonlinear. → we cite these for "named attributes recoverable but
   weak," then add what they don't: the **operational calibrated SV budget** and that the **residual carries
   verification**.
4. **Concept Bottleneck + residual**: Koh et al. 2020 (CBM); residual/post-hoc/label-free CBM variants;
   Chen et al. 2019 (ProtoPNet, exemplar reasoning). → we port concept+residual to SV embeddings and surface the
   residual by exemplar.
5. **Audio-LLM tool-use / weakness**: LALM SV/eval (ICLR 2025, openreview U42TkrEDzb ≈ ren2025allmsv);
   Audio-Maestro (2510.11454); "Towards Reliable LALM" (ACL 2025 findings-acl.56).
6. **Forensic phonetics individuation**: long-term formant distributions (Nolan / French); voice quality
   (Laver VPA); Skarnitzl, Volín (Czech forensic phonetics). → C1's forensic due-diligence uses these and
   quantifies their limit (explain 2.5% of residual).
7. **Speaker disentanglement**: same family as 2302.02742; we do not pursue disentanglement, we measure the
   verbalizable budget.

## 4. Net novelty (what is first/unique)

- **First** to cast "verbalizability of speaker identity" as an **operationally-calibrated verification-budget
  decomposition** (not a leakage probe, not attribute-recoverability) — distinct from all probing work in §3.3.
- **First** to fuse forensic LR + **audio-LLM orchestration (perception-in-tools)** + **faithfulness-verified
  forensic trace + residual exemplars** into one SV reasoner — distinct from ExPO (phonetic-only) and
  Audio-Maestro/SpeakerSleuth (LALM self-perceives/decides).
- **Honest selling point**: the reasoner does **not** beat the dual-encoder (≈1.16%); the value is
  interpretability + calibration + verifiability — the piece none of the neighbors synthesize.

## 5. Anticipated reviewer concerns (pre-empt)

1. "Just embedding probing (known)?" → No: operational calibrated SV budget + forensic due-diligence + the reasoner.
2. "Residual = embedding, so reasoner doesn't beat the dual-encoder." → Correct and stated; contribution is
   interpretability/calibration/verifiable reasoning, not accuracy. Honesty is the defense.
3. "If the LLM can't perceive, why audio-LLM?" → Perception in tools; audio only for orchestration; we quantify
   the (modest) gain via System 0/1/2; ≈parity or slight gain is on-narrative.
4. "Verbalizability number is metric-dependent (AUC vs Cllr diverge ~35 pts)." → Lead operational metrics, report
   all three ratios, explicitly flag AUC overstates weak scorers at the saturated end.
5. "Single corpus (Vox1-O)." → Acknowledge; canonical; cross-lingual deferred to the journal (TASLP) extension.
6. **ExPO collision** → cite explicitly + a one-line "ours vs ExPO" (LR-fusion reasoner + orchestration +
   verbalizability + faithfulness; ExPO has none). **TODO: read ExPO (ma2025expo, IEEE SPL 2025) to draw the
   precise boundary.** (The earlier "PhiNet, arXiv 2604.01590" entry was a FABRICATED citation — removed 2026-06-05.)

## 6. Sources (web-verified URLs; convert to proper refs + DOIs at drafting)

- Residual Information in Deep Speaker Embeddings — https://arxiv.org/abs/2302.02742
- ExPO (explainable/phonetic-interpretable SV) — ma2025expo, IEEE SPL 2025 [URL/DOI TBD — VERIFY at drafting; the prior "PhiNet https://arxiv.org/html/2604.01590" was a FABRICATED entry, removed 2026-06-05]
- Cllr / logistic-regression calibration+fusion tutorial — https://arxiv.org/pdf/2104.08846
- Forensic LR robust estimation (Comput. Speech Lang. 2007) — https://www.sciencedirect.com/science/article/abs/pii/S0885230805000513
- Probing x-vectors (Povey) — https://www.danielpovey.com/files/2019_asru_probing_xvectors.pdf
- Explaining Speaker and Spoof Embeddings via Probing — https://arxiv.org/pdf/2412.18191
- Probing Speaker-specific Features — https://arxiv.org/html/2501.05310v1
- Demographic Attributes from WavLM Embeddings — https://arxiv.org/html/2502.12007
- Audio-Maestro (tool-augmented LALM reasoning) — https://arxiv.org/html/2510.11454v1
- SpeakerSleuth (LALM speaker-consistency judge) — https://arxiv.org/html/2601.04029v2
- LALM evaluation (ICLR 2025) — https://openreview.net/pdf?id=U42TkrEDzb
- Towards Reliable LALM (ACL 2025 findings) — https://aclanthology.org/2025.findings-acl.56.pdf
- The role of score calibration in speaker recognition — https://www.researchgate.net/publication/354146038
