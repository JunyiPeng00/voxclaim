# ICASSP Outline + Novelty Analysis (ANALYSIS-LED)

> ⭐ UPDATE 2026-06-07b: PRIMARY backbone = **W2V-BERT-2.0+MHFA (Vox1-O ~0.229% EER)**; WavLM-Base+MHFA (1.165%) =
> SECONDARY robustness column ("finding is backbone-robust across a near-SOTA and a weaker system"). AS-Norm cohort
> changed K=10 → **all utterances per speaker** (W2V-BERT all-utts cohort = the existing spk_xvector.ark). ⚠ All EER
> numbers below are the OLD K=10 / WavLM-primary values — PENDING a consolidated all-utts-cohort re-run (E1 budget +
> E3 reasoner + E7 System0 + E2 residual-R², both backbones); refresh before finalizing. Qualitative story unchanged.

> Produced 2026-06-05. FRAMING (locked): analysis-led, NOT "we propose a method". Tone: "we analyze/show/quantify".
> Centerpiece = audio-LLM speaker perception DISSOCIATES — hears WHAT (content) but not WHO (identity).
> Method = measurement APPARATUS (calibrated per-tier LR reasoner + faithfulness-verified trace + residual exemplars
> + the verbalizability-budget metric), NOT a better SV system. Venue: ICASSP (4 pp) for now; Interspeech fallback.
> Numbers: substrate FINAL; E4 dissociation = PILOT n=14 (needs scaling); E5 encoder-probe in flight. Verify every
> citation at drafting (IRON RULE; PhiNet 2604.01590 was fabricated → ExPO ma2025expo). Forensic grounding =
> de Jong-Lendle 2022 (VERIFIED, DOI 10.1007/978-3-030-84330-4_99); see related_work_positioning.md §3 item 8.

## Title options
1. **Hears What, Not Who: An Anatomy of Audio-LLM Speaker Perception**
2. The Words, Not the Voice: Why Audio-LLMs Transcribe a Speaker but Cannot Verify One
3. The Un-nameable Speaker: Content-vs-Identity Dissociation in Audio-LLM Perception

## Abstract (~140w sketch)
Speaker identity is largely un-nameable; on VoxCeleb1-O the nameable demographic + forensic-phonetic parameter set
is near-chance at the operating point while an un-nameable residual carries verification. Within a strict
architecture — perception in calibrated comparators, the decision in a calibrated likelihood-ratio head, the
audio-LLM only orchestrating/narrating — we find the audio-LLM's speaker perception *dissociates*: it transcribes
WHAT is said (ASR-grounded) but fabricates WHO said it (acoustic/identity claims, wrong on different-speaker pairs).
Faithful forensic explanation is achievable only by architecture (tool-grounding + a verifier), not by the LLM
alone; letting it orchestrate with audio adds no decision value. We operationalize the forensic auditory-acoustic
parameter set + the IAFPA/ENFSI likelihood-ratio reporting standard as a calibrated, faithfulness-verified
apparatus. This is an analysis + a verifiable apparatus, not a new SV system (it does not beat the dual encoder).

---

## Section-by-section outline (4 pp budget)

### 1. Introduction (~0.75 pp)
- Hook: audio-LLMs are pointed at speaker tasks; *what do they actually perceive about a speaker?*
- Two-step thesis: (i) identity is mostly **un-nameable** (budget); (ii) the audio-LLM's perception **dissociates** —
  *what* (content) vs *who* (identity).
- Forensic bridge (framing): forensic phonetics already suspected the nameable/resonance parameter set has an
  inherent ceiling (French & Stevens 2013); we turn that qualitative prediction into a **calibrated measurement**.
- Position vs prior: LALMs that self-perceive **and** self-decide (Audio-Maestro/SpeakerSleuth) — we pin perception
  in tools and *diagnose* the LLM. Distinct from authors' own SLT paper (black-box 8-LALM accuracy): this is a
  perception ANATOMY (content/identity dissociation, ASR-ground-truthed, caught confabulation) + faithfulness.
- Contributions (4): calibrated **verbalizability-budget**; **content/identity perception dissociation** (center);
  **faithfulness-as-architecture** (meeting the forensic LR-reporting standard); the **orchestration null**.
  Explicitly NOT a SOTA claim.

### 2. Apparatus & Setup (~0.7 pp) — the measurement instrument, not a "system"
- SV on VoxCeleb1-O (SV-full + AS-Norm); WavLM-Base+MHFA backbone (1.165% EER).
- Per-tier **calibrated-LR decomposition**, grounded in the forensic auditory-acoustic parameter set
  (de Jong-Lendle 2022 §5): **T1** named traits = F0/pitch (mean/mode/sentence-final-fall/Varko; Künzel 1987,
  Jessen 2005), accent/dialect, age; **T2** phonetic style = voice quality (Laver 1980; jitter/shimmer/HNR) +
  F0 dynamics + LTF (Nolan/French); **T3** residual + nearest exemplars. Calibrated log-LR (Cllr).
- The **verbalizability-budget metric**; the perception-in-tools architecture (decision = calibrated LR head;
  LLM = orchestrate/narrate only) + `verify_trace`.
- **Trace meets the forensic reporting standard** (IAFPA Code of Practice §4 / ENFSI 2015 / French 2017): verbal
  strength on a shown scale, LR-of-evidence phrasing, explicit limitations; **`verify_trace` adds a
  no-transposed-conditional check** — the trace reports "evidence is k× more likely under same- than
  different-speaker", never a posterior identity or prior odds (avoids the Prosecutor's Fallacy; Champod & Meuwly
  2000, Jessen 2011, Rose 2002).
- Models: Qwen3-Omni (audio-LLM under study); Qwen3-ASR (content-grounding probe).

### 3. The Verbalizability Backbone — identity is un-nameable (~0.55 pp) — **Table 1**
- Named+phonetic → ~18% EER, **near-chance operating point** (minDCF≈0.99, Cllr≈0.57); full 1.165%; residual-alone
  4.586%; calibrated 3-tier fusion weight ≈**0.98 on residual**, ≈0 on named.
- Forensic due-diligence: 3-system-consensus pitch rules out octave artifact; LTF/LTAS add <1pp and explain only
  **R²≈2.5%** of the residual.
- **Forensic framing**: this calibrated ceiling is the quantitative confirmation of French & Stevens (2013)'s
  prediction that the nameable resonance/anatomical parameter set is inherently limited.

### 4. Perception Dissociation: hears WHAT, not WHO (~0.85 pp, **CENTER**) — **Table 2 + Fig 1**
- ASR-ground-truthing of the audio-LLM's free-text rationales: **content claims grounded** (transcript truly
  contains "John/cat/coffee/crying/pajamas"; "artist/respect/parents-children"); **acoustic/identity claims
  hallucinated** and **factually wrong** ("same voice / highly consistent" on *different*-speaker pairs).
- Confound control: content that "matched" across enroll/test traces to **same-source video**, not voice.
- **Mechanism** (encoder-probe, IN FLIGHT — mark pending): frozen open audio-LLM encoders + MHFA + SV head vs
  WavLM-MHFA 1.165% → speaker-info bottleneck in the **speaker-invariant encoder**.
- ⚠ SCALE: pilot is n=14; the paper-grade version needs N≈300–500 (E4 scaling run) with grounded/confabulated
  rates + CIs + DIFF-error rate.

### 5. Faithful Explanation & the Orchestration Null (~0.5 pp)
- Faithfulness: tool-grounded + `verify_trace` → ~**100%** faithful narration (3,000 trials); free-rein audio →
  confabulation. → faithfulness is **architectural** (meets the forensic LR-reporting standard); the LLM can't
  self-police.
- Orchestration null: cost-accuracy cascade **strictly dominated by T3-only** (cheapest *and* lowest EER 1.165% <
  1.212% reveal-all); audio-on (System2) adds no decision value and *induces* the violations; audio-off (System1)
  stays clean. (System1/System2 quantified by the E4 scaling run; current = pilot.)

### 6. Related Work (~0.25 pp, compressed) — see related_work_positioning.md
- ExPO (phonetic-interpretable SV); Audio-Maestro/SpeakerSleuth (self-perceive+decide); embedding-probing
  (Wang/Povey; 2412.18191; 2501.05310; 2502.12007); forensic LR/Cllr + reporting standard (de Jong-Lendle 2022;
  Brümmer; González-Rodríguez; ENFSI; French 2017); CBM/ProtoPNet. + explicit **SLT differentiation**.

### 7. Conclusion & Limitations (~0.3 pp)
- Keep perception in calibrated tools; the LLM hears words, not voices; its safe role = faithful, standard-compliant
  narrator. Limits: single corpus (Vox1-O); one generative audio-LLM family; dissociation sample (scaling); encoder
  probe pending; automated comparators ≠ human expert casework (forensic chapter is grounding/standard, not a claim
  to reproduce casework).

**Tables/Figures**: Table 1 (verbalizability budget), Table 2 (content/identity dissociation rates), Fig 1
(example dissociation trace: content grounded vs identity confabulated, with calibrated LR + exemplar).

---

## Novelty analysis (grounded in the literature)

### Genuinely first / novel
1. **Content/identity perception dissociation in a generative audio-LLM, ASR-ground-truthed** (center). Probing work
   probes discriminative *embeddings* for recoverable attributes; nobody has shown the *generative* audio-LLM's
   reasoning dissociates content(real)/identity(confabulated) with transcript ground truth + caught wrong-on-DIFF.
2. **Verbalizability budget as an operationally-calibrated quantity** (EER/minDCF/Cllr), not leakage probing / not
   attribute recoverability; + quantifies the French & Stevens (2013) forensic ceiling prediction.
3. **Faithfulness-as-architecture meeting the forensic LR-reporting standard** — tool-grounding + a verifier with a
   no-transposed-conditional check; the LLM cannot self-police (free-rein → confabulation).
4. Synthesis: a perception-in-tools architecture + the orchestration null + the encoder mechanism = a coherent
   diagnostic counterpoint to "LALMs that self-perceive and self-decide".

### Nearest neighbors & how we differ — see related_work_positioning.md §2 + §3 (table + items).

### Reviewer attack surface + pre-empts
- "No SOTA / doesn't beat baseline" → explicitly not an accuracy claim; apparatus ≈ full-embedding by design.
- "LALMs are weak is unsurprising" → headline is not "weak" but the DISSOCIATION (content real / identity confab /
  wrong-on-DIFF) + mechanism (encoder) + the calibrated budget. Reframe weak → anatomy + why.
- "Single corpus Vox1-O" → acknowledge; canonical; cross-lingual = future.
- **SLT self-overlap** → SLT = black-box 8-LALM accuracy benchmark; THIS = perception anatomy under
  perception-in-tools + ASR ground truth + faithfulness + forensic LR standard. Cite & distinguish explicitly.
- "One LLM family (Qwen3-Omni)" → acknowledge; encoder-probe spans multiple open encoders for the mechanism.
- "Interpretability is ad-hoc" → tiers ARE the forensic auditory-acoustic parameter set (de Jong-Lendle 2022);
  trace meets IAFPA/ENFSI reporting standard. Disciplinary grounding, not ad-hoc.

### Honesty flags (do not overclaim)
- Centerpiece (E4 dissociation) is currently **n=14** → the single experiment that must scale (N≈300–500) before
  this is paper-grade. (Doubles as E8 System1/2 quantification.)
- Encoder-probe (E5) IN FLIGHT — mark pending; §4 can stand on dissociation alone if it doesn't land in time.
- All citations verify at drafting (PhiNet was fabricated). de Jong-Lendle 2022 = VERIFIED by reading.

## Experiment map (status)
E1 verbalizability ladder ✅ | E2 forensic due-diligence ✅ | E3 calibrated reasoner (B1) ✅ |
**E4 ★ content/identity dissociation ⚠ n=14 PILOT (scale to N≈300–500 = the gate)** |
E5 encoder-probe 🔄 in flight | E6 faithfulness (B2, 3000) ✅ | E7 orchestration cost-accuracy null (System0) ✅ |
E8 System0/1/2 LLM arms ⚠ n=14 pilot (produced by the E4 scaling run).
