# ICASSP "Speaker Reasoner" — Related-Work Positioning & Contribution

> Orchestrator-produced positioning for the ICASSP paper (verbalizability 底座 + System 2 Speaker Reasoner).
> Source-grounded via web search 2026-06-05. **All citations are landmarks — verify DOIs at drafting (IRON RULE).**
> Closest-prior threats flagged. Use this to draft Intro + Related Work + the "novelty" paragraph.

---

> ⭐ FRAMING PIVOT (2026-06-05, Principal): the paper is ANALYSIS-LED, not a "we propose a method" paper. All the
> robust results are analytical (verbalizability budget, residual carries the decision, forensic phonetics recovers
> only ~2.5%, orchestration can't help, audio-LLM neither recovers nor can be trusted to perceive identity). The
> calibrated forensic-LR reasoner + faithfulness-verified trace + the verbalizability-budget METRIC are the
> methodological APPARATUS/contribution (the instrument that makes the analysis measurable + per-case interpretable),
> NOT a "better SV system". The audio-LLM is a CONTROLLED PROBE (System 1 audio-off = faithful keeper; System 2
> audio-on = cautionary control that oversteps + misjudges identity by ear). Tone: "we analyze/show/quantify".

## 0. One-line framing

We analyze, on a canonical SV benchmark with operationally-calibrated metrics, how much of a speaker's
**verification discriminability** is *verbalizable* (nameable demographic + forensic-phonetic attributes) vs an
*un-nameable residual* — finding the residual carries verification while named+phonetic evidence is near-chance at
the operating point — and we show that an audio-LLM neither recovers this residual (encoder probe) nor can be
trusted to perceive identity by ear (it asserts a match between *different* speakers), so verification must keep
perception in calibrated tools. Our apparatus is a per-tier calibrated likelihood-ratio reasoner with
faithfulness-verified forensic traces and residual exemplars; the LLM is used only to narrate (audio-off), never to
perceive or decide.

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
| **★ PhiNet** (phinet2026, arXiv 2604.01590, IEEE TASLP 2026; Ma, Wang, Liu, Li) — phonetic-interpretable SV, **explicitly motivated by forensic speaker comparison**; comparable-not-better accuracy | **CLOSEST NEIGHBOR** (same group as ExPO). Phoneme-level local + global interpretability; claims phonetic evidence carries verification. | We are partly in **productive tension**: on operational calibrated metrics we show phonetic/named evidence is **near-chance at the operating point** and the decision lives in an **un-nameable residual** — so phonetic interpretability, while valuable for transparency, explains little of actual discriminability. We add the verbalizability budget + audio-LLM perception dissociation (hears-what-not-who) + calibrated-LR + faithfulness verification + residual exemplars. **VERIFIED REAL 2026-06-07 (was wrongly purged 2026-06-05 as "fabricated").** |
| **ExPO** (ma2025expo, IEEE SPL 2025; same authors) — explainable phonetic-trait SV | Phonetic-trait interpretability for SV | Same group/line as PhiNet; same differentiation. |
| **SpeakerLLM** (tan2026speakerllm, arXiv 2605.15044; Nam et al.) — speaker-specialized audio-LLM for **verification reasoning with decision traces** | **CLOSE audio-LLM neighbor**: trains an audio-LLM that produces verdicts + reasoning traces (hierarchical speaker tokenizer). | They make the **LLM perceive + decide + trace** (trained). We keep **perception in tools, decision in a calibrated head**, the LLM only narrates; and we *show* the audio-LLM cannot perceive identity (dissociation). Diagnostic counterpoint. |
| **Audio-Maestro** (2510.11454) / **SpeakerSleuth** (2601.04029) / speech-aware-LLM SV (anon2026speakeraware 2603.10827) | Tool-augmented LALM reasoning / LALM speaker-consistency judges / speech-aware-LLM SV eval+augmentation | Their LALMs **perceive + decide**. We keep perception in calibrated tools, decision in a calibrated head; the LLM only orchestrates/narrates — directly addressing the "LALM weak at low-level acoustics" finding (anon2026speakeraware reports EER >20% on Vox1, consistent with our dissociation). |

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
8. **★ Forensic speaker comparison — grounding + reporting standard (de Jong-Lendle 2022, *Language as Evidence*,
   Springer, DOI 10.1007/978-3-030-84330-4_99 — VERIFIED by reading the chapter).** Three uses:
   (a) **Parameter-set grounding**: our named tiers ARE the standard forensic auditory-acoustic parameter set —
   T1 ← F0 (mean/mode/sentence-final fall/**Varko** variation coefficient; Künzel 1987, Jessen et al. 2005),
   accent/dialect (§5.2), age (§5.4); T2 ← voice quality (**Laver 1980** classification, VoQS, jitter/shimmer/HNR;
   §5.1.2) + F0 dynamics + LTF (Nolan/French); the rhythm/idiolect we ablated to RED ← articulation-rate/pausing/
   rhythm (§5.3). So our budget is a statement about the *forensic parameter set's* verification power, not ad-hoc
   tiers. (b) **A forensic prediction we quantify**: French & Stevens (2013, pp. 189–190, in de Jong-Lendle) argue
   automatic systems read supra-laryngeal resonance, which is anatomically constrained with minimal inter-speaker
   variation within gender/age/group (Xue & Hao 2006) + vocal-tract plasticity (Nolan 1983) → a *performance ceiling
   unlikely to be surmounted by technical development*. We turn this qualitative forensic prediction into a
   **calibrated measurement** (named near-chance, minDCF≈0.99). (c) **Reporting standard = our trace's target**:
   IAFPA Code of Practice §4 (report understandable by non-specialists / scale shown / limitations stated) +
   logically-correct LR phrasing "results are k× more likely under same- than different-speaker" (French 2017;
   ENFSI 2015) + the **Prosecutor's Fallacy / transposed conditional** caution (Champod & Meuwly 2000; Jessen 2011;
   Rose 2002). → our faithfulness-verified trace is designed to MEET this standard, and `verify_trace` adds a
   **no-transposed-conditional check** (the trace reports an LR of the evidence, never a posterior identity / prior
   odds). [Sub-citations are real refs cited in the chapter — verify full refs/DOIs at drafting per IRON RULE.]

## 4. Net novelty (what is first/unique)

- **First** to cast "verbalizability of speaker identity" as an **operationally-calibrated verification-budget
  decomposition** (not a leakage probe, not attribute-recoverability) — distinct from all probing work in §3.3.
- **First** to fuse forensic LR + **audio-LLM orchestration (perception-in-tools)** + **faithfulness-verified
  forensic trace + residual exemplars** into one SV reasoner — distinct from ExPO (phonetic-only) and
  Audio-Maestro/SpeakerSleuth (LALM self-perceives/decides).
- **Honest selling point**: the reasoner does **not** beat the dual-encoder (≈1.16%); the value is
  interpretability + calibration + verifiability — the piece none of the neighbors synthesize.
- **First** to turn the forensic-phonetic prediction that nameable resonance/anatomical features have an inherent
  ceiling (French & Stevens 2013) into an **operationally-calibrated measurement** on a canonical SV benchmark, and
  to make the explanation trace meet the forensic LR-reporting standard (IAFPA/ENFSI) with a machine-verified
  no-transposed-conditional check.

## 5. Anticipated reviewer concerns (pre-empt)

1. "Just embedding probing (known)?" → No: operational calibrated SV budget + forensic due-diligence + the reasoner.
2. "Residual = embedding, so reasoner doesn't beat the dual-encoder." → Correct and stated; contribution is
   interpretability/calibration/verifiable reasoning, not accuracy. Honesty is the defense.
3. "If the LLM can't perceive, why audio-LLM?" → Perception in tools; audio only for orchestration; we quantify
   the (modest) gain via System 0/1/2; ≈parity or slight gain is on-narrative.
4. "Verbalizability number is metric-dependent (AUC vs Cllr diverge ~35 pts)." → Lead operational metrics, report
   all three ratios, explicitly flag AUC overstates weak scorers at the saturated end.
5. "Single corpus (Vox1-O)." → Acknowledge; canonical; cross-lingual deferred to the journal (TASLP) extension.
6. **PhiNet/ExPO collision (closest)** → both are REAL (Ma/Wang/Liu/Li; PhiNet=TASLP 2026 forensic-motivated,
   ExPO=SPL 2025). Cite both + the productive-tension one-liner: PhiNet/ExPO offer phonetic interpretability and
   assume phonetic evidence carries verification; we show (operational calibrated) it is near-chance and the
   un-nameable residual decides. Our adds: verbalizability budget + audio-LLM dissociation + calibrated-LR +
   faithfulness verification + residual exemplars. **CORRECTION 2026-06-07: PhiNet (2604.01590) was wrongly purged
   2026-06-05 as "fabricated"; WebFetch-verified real (IEEE TASLP-accepted, GitHub mmmmayi/PhiNet). Restored.**
7. **SpeakerLLM collision** (tan2026speakerllm, 2605.15044) — trains an audio-LLM for SV reasoning + decision traces;
   closest audio-LLM neighbor. Differentiate: perception-in-tools + we *show* the audio-LLM can't perceive identity.

## 6. Sources (web-verified URLs; convert to proper refs + DOIs at drafting)

- Residual Information in Deep Speaker Embeddings — https://arxiv.org/abs/2302.02742
- ExPO — ma2025expo, IEEE SPL 2025, arXiv 2501.05729, DOI 10.1109/LSP.2025.3530850 [VERIFIED 2026-06-07]
- **PhiNet — phinet2026, arXiv 2604.01590, IEEE TASLP 2026 (Ma, Wang, Liu, Li) [VERIFIED 2026-06-07 via WebFetch; was wrongly purged 2026-06-05 as fabricated — it is REAL, closest neighbor, forensic-motivated]**
- SpeakerLLM — tan2026speakerllm, arXiv 2605.15044 (Nam, Heo, Bae, Yu, Chung) [VERIFIED]; Audio-Maestro 2510.11454 (Lee, Lin, Lee) [VERIFIED]; SpeakerSleuth 2601.04029 (Lee, Pyo, Seo, Jo) [VERIFIED]; speech-aware-LLM SV 2603.10827 (Thebaud et al.) [VERIFIED]; ren2025allmsv 2509.19755 [VERIFIED]
- Cllr / logistic-regression calibration+fusion tutorial — https://arxiv.org/pdf/2104.08846
- Forensic LR robust estimation (Comput. Speech Lang. 2007) — https://www.sciencedirect.com/science/article/abs/pii/S0885230805000513
- **de Jong-Lendle, G. (2022). Speaker Identification. In Guillén-Nieto & Stein (Eds.), Language as Evidence. Springer. DOI 10.1007/978-3-030-84330-4_99 — VERIFIED (read in full; local copy paper/de Jong-Lendle (2022) - speaker identification.pdf).** Forensic-grounding anchor; chapter cites the sub-refs below.
- Forensic refs cited within de Jong-Lendle 2022 (verify full refs/DOIs at drafting): French & Stevens (2013, perf-ceiling of resonance features); Laver (1980, voice-quality classification); Künzel (1987) & Jessen et al. (2005, F0/Varko); Nolan (1983, vocal-tract plasticity); Xue & Hao (2006, minimal inter-speaker VT variation); Champod & Meuwly (2000) & Rose (2002) & Jessen (2011, prosecutor's fallacy / LR reporting); French (2017) & ENFSI (2015, LR-reporting guidelines); Gold & French (2011, practitioner survey); IAFPA Code of Practice §4.
- Probing x-vectors (Povey) — https://www.danielpovey.com/files/2019_asru_probing_xvectors.pdf
- Explaining Speaker and Spoof Embeddings via Probing — https://arxiv.org/pdf/2412.18191
- Probing Speaker-specific Features — https://arxiv.org/html/2501.05310v1
- Demographic Attributes from WavLM Embeddings — https://arxiv.org/html/2502.12007
- Audio-Maestro (tool-augmented LALM reasoning) — https://arxiv.org/html/2510.11454v1
- SpeakerSleuth (LALM speaker-consistency judge) — https://arxiv.org/html/2601.04029v2
- LALM evaluation (ICLR 2025) — https://openreview.net/pdf?id=U42TkrEDzb
- Towards Reliable LALM (ACL 2025 findings) — https://aclanthology.org/2025.findings-acl.56.pdf
- The role of score calibration in speaker recognition — https://www.researchgate.net/publication/354146038
