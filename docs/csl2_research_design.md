# VoxClaim → CSL 2.0 Journal Extension: Scientific Problem Formulation & WeSpeaker Reuse Architecture

## 1. Overarching Scientific Problem

The ICASSP conference paper (*VoxClaim: Audio-LLMs Receive Speaker Identity Intact, Then Fabricate It*) established an empirical paradox:
1. Frozen audio encoders inside frontier Audio-LLMs already preserve near-SOTA speaker-verification information (0.23%–2.94% EER across 6 models via linear/MHFA probing); yet
2. When prompted to verify and explain speaker identity, Audio-LLMs emit fluent perceptual voice rationales that track supplied verdicts rather than the waveform, while accurately reporting lexical content from the exact same audio clips (content-vs-identity dissociation).

A **Computer Speech & Language (CSL)** journal article must move beyond documenting the paradox on one celebrity dataset to answering **why the paradox occurs structurally, where speaker identity is lost or ignored inside the architecture, what any faithful natural-language explanation can legitimately express, and what happens to human decision-makers when models fabricate explanations**.

> **Core Scientific Thesis (CSL 2.0):**
> Faithful explainable speaker verification faces a **two-sided bottleneck**: (i) an *epistemic verbalizability gap* between explicit forensic-phonetic attribute inventories and high-dimensional acoustic speaker identity, which bounds what any honest natural-language explanation can attribute to nameable voice traits; and (ii) a *multimodal routing failure* inside Audio-LLMs where linearly encoded speaker identity survives audio encoding (and partially enters the LLM decoder) yet fails to causally govern text generation, causing models to confabulate perceptual justifications that increase human over-reliance on verification errors unless constrained by a verified, residual-disclosing System-2 architecture.

---

## 2. Four Falsifiable Research Questions (RQ1–RQ4)

### RQ1 — Epistemic Verbalizability Gap (Pillar 1)
> *Under strict dual-endpoint speaker-disjoint evaluation and flexible nonlinear fusion (`logistic`, `hist_gbdt`, `mlp`), how much speaker-verification information is operationally recoverable from an explicit forensic-phonetic attribute inventory (T1 categorical traits + T2 acoustic/prosodic/spectral descriptors), and how much informative power remains strictly in the orthogonal acoustic residual (T3)?*

- **Falsifiable Hypothesis (H1):** Under strict dual-endpoint speaker-disjoint evaluation on the full Vox1-O / Vox1-H benchmarks, operational verbalizable information from the frozen T1+T2 attribute inventory saturates substantially below full speaker embeddings even under nonlinear fusion (`hist_gbdt`, `mlp`), leaving a large operational residual (`vfrac < 0.70`, verbalizable EER $\ge 10\times$ full EER; preliminary 4,000-trial pilot yields `n_eval = 2,425` [2,027 target / 398 non-target], `vfrac = 0.511–0.549`, EER `14.1–16.3%` vs `0.60–0.79%` full). Consequently, forcing an Audio-LLM to justify every verification verdict solely in named voice traits induces systematic ungrounded rationalization whenever the orthogonal acoustic residual drives the decision.
- **Rigor Guards & ICASSP Transparency Disclosures:**
  - Dual-endpoint speaker-disjoint CV (`speaker_pairs`, zero train/test speaker overlap on both `enroll` and `test` endpoints, cross-partition exclusions audited; full 37,611-trial evaluation with per-attribute feature vectors + Vox1-H / same-sex controls required for journal claims, replacing the 2-scalar 4,000-trial pilot).
  - Transparent disclosure of frozen ICASSP B1 artifacts: frozen `T1` carries near-zero calibration weight (`coef = 5.4e-6`, AS-Norm lower tail `-380,963`), and the field labeled `"T3"` in frozen B1 traces stores `S_full_asnorm` (rather than the orthogonalized residual).
  - Exact linearly interpolated ROC EER + tie-grouped `min_dcf` + non-parametric PAV `min_cllr_pav` vs held-out calibrated `cllr_actual_cv` (no overclaim of an open-set information-theoretic upper bound).
  - Non-circular **explanation-channel `C_llr`** (`explanation_channel_cllr`) paired with verdict-only/score-only ablations and content-verified matched-coverage comparison (`ReferenceTraceableNarrator` vs `DeterministicTemplateNarrator` vs Audio-LLM).
- **Reusable Components:** `spkreasoner.core.{metrics,residual,traits,calibration}`, `spkreasoner.system2.{pillar1,trace_ops,verifier}`, `spkreasoner.bin.eval_pillar1`.

### RQ2 — Causal Mechanism of Perceptual Confabulation (Pillar 2)
> *When Audio-LLMs generate perceptual voice rationales, to what extent are those rationales causally controlled by (a) supplied verdicts/operating thresholds, (b) supplied voice-attribute cards, versus (c) the actual input audio waveforms?*

- **Falsifiable Hypothesis (H2):** Across a crossed orthogonal counterfactual design separating declared deployment-support threshold shifts (`admissible_threshold_range`) from positivity-violating stress tests (`inconsistent_with_llr`, `wrong_attribute`, `swapped` audio), Audio-LLM rationales predominantly track supplied verdicts and parrot injected false attributes while ignoring acoustic speaker identity — whereas lexical content claims remain ASR-grounded (`eval.dissociation.ground_content_claim`), proving selective modality decoupling rather than global audio blindness.
- **Rigor Guards:**
  - Strict regime segregation: `deployment_support` (declared threshold policy) vs `threshold_consistent` vs `stress_test`.
  - Same-video confound stratification (`same_video_flag`), refusal & format-failure manipulation checks, negation/correction-aware attribute parroting vs recovery scoring, and disclaimer-aware perceptual claim detection.
- **Reusable Components:** `spkreasoner.eval.dissociation`, `spkreasoner.system2.{interventions,trace_ops}`, `spkreasoner.bin.eval_interventions`.

### RQ3 — Mechanistic Localization Across Encoder → Projector → Decoder & Non-Celebrity Generalization (Pillar 3)
> *Along the Audio-LLM processing pipeline (audio encoder → multimodal adapter → LLM decoder), where does linear vs nonlinear speaker identity persist, and does decoder text generation causally route through that speaker representation?*

- **Falsifiable Hypothesis (H3):** Speaker identity peaks in interior/late audio-encoder layers (E5 head-free cosine+AS-Norm EERs of 14–45%, distinct from trained MHFA probe EERs of 0.23–2.94%) and remains linearly decodable in early decoder audio-token states (verified via Control-Task Selectivity and normalized Online MDL to rule out probe memorization). Under a strict **3-way disjoint split** (`eraser_train` / `probe_train` / `holdout`) comparing affine-preconditioned LEACE vs equal-rank and distortion-matched random-subspace erasure, nonlinear residual probing (`rbf_svc`/`mlp`), and same-text different-speaker minimal-pair activation patching (`DecoderHookController`), erasing the linear speaker subspace reduces independent post-LEACE linear probe accuracy to near-chance while leaving decoder speaker-verification rationale behavior substantially unchanged (or far less sensitive than encoder-level speaker identity), with real decoder WER/PPL controls confirming lexical fluency is preserved.
- **Non-Celebrity Generalization Control:** Evaluate outside VoxCeleb using dataset-agnostic Kaldi/TSV/JSONL manifests (`AudioManifestResolver` with anti-aliased `resample_poly` downsampling) on non-celebrity corpora (e.g., VCTK parallel minimal pairs, CNCeleb, forensic corpora) to rule out celebrity pretraining memorization.
- **Reusable Components:** `spkreasoner.dataset`, `spkreasoner.models`, `spkreasoner.encoder_probe.{adapters,heads,checkpoints,perlayer,causal_probe}`, `spkreasoner.bin.eval_causal_probe`, `examples/non_celebrity/v1/`.

### RQ4 — Human Decision Consequence & Verified System-2 Mitigation (Pillar 4 / Over-Reliance RCT)
> *Do fabricated perceptual Audio-LLM explanations increase human over-reliance on incorrect backend verdicts relative to a `verdict_only` control, and does a strictly verified, residual-disclosing System-2 narrator (`ReferenceTraceableNarrator`) reduce over-reliance?*

- **Falsifiable Hypothesis (H4):** On oversampled backend errors (≥50% error quota for statistical power given ~0.23–1.2% backbone EER) under stratified randomized blinded assignment (`verdict_only` vs `audio_llm_fabricated` vs `reference_traceable`), fluent perceptual fabrications increase error-following relative to `verdict_only`, while strictly verified residual-disclosing explanations lower error-following and improve appropriate reliance.
- **Rigor Guards:**
  - Stratified random assignment across arms (`randomize_conditions`), fail-closed missing-arm guard, strict error quota enforcement, speaker-ID/trial-ID/condition blinding leak audit, Fleiss' $\kappa$, and item-mean-consistent two-way crossed speaker × rater bootstrap CIs + shared-resample contrast CIs vs `verdict_only`.
  - Explicit scope boundary: measures controlled human decision over-reliance on benchmark errors; does **not** claim judicial or legal LR admissibility.
- **Reusable Components:** `spkreasoner.system2.{over_reliance,verifier,pillar1}`, `spkreasoner.bin.eval_over_reliance`.

---

## 3. ICASSP v1 ↔ CSL 2.0 Shared WeSpeaker Component Reuse Matrix

Both `examples/voxceleb/v1_icassp/` (ICASSP v1 frozen-data reproduction & parity) and `examples/voxceleb/v2/` (CSL 2.0 journal pipeline) share the decoupled WeSpeaker Layers 0–4 core (`core/`, `utils/`, `dataset/`, `features/`, `models/`, `encoder_probe/`, `eval/`, `system2/`, `bin/`). Note that 11 legacy ICASSP root script modules (~9,400 LOC, plus `encoder_probe/scoring.py`) remain retained in-tree strictly for backward compatibility with frozen paper scripts and are not invoked by the decoupled `v1_icassp`/`v2` pipelines.

| Layer | Namespace | Reused by ICASSP v1 (`v1_icassp`) | Reused by CSL 2.0 (`v2` & `non_celebrity/v1`) |
|---|---|---|---|
| **Layer 0** | `core.{metrics,calibration,residual,scores,traits,errata}` & `utils` | Exact EER / legacy EER parity, PAV `C_llr`, B1 7-mask calibration, errata | Operational gap metrics, balanced log-LR calibration, non-celebrity scoring |
| **Layer 1** | `dataset` & `features` | T1/T2/T3 feature decomposition & AS-Norm | Anti-aliased Kaldi/TSV/JSONL `AudioManifestResolver` for VCTK/CNCeleb |
| **Layer 2** | `models` & `encoder_probe` | E5 per-layer curves & MHFA/SVHead checkpoints | Control-Task selectivity, Online MDL, out-of-sample LEACE, `DecoderHookController` |
| **Layer 3** | `eval.dissociation` & `system2` | Strict `verify_trace`, sign-aligned `calibrated_decisive_tier`, E4 ASR grounding | Pillar 1 nonlinear gaps & narrators, Pillar 2 positivity grid, Over-Reliance RCT |
| **Layer 4** | `bin/*` | `eval_v1_icassp`, `run_errata`, `compute_metrics` | `eval_pillar1`, `eval_interventions`, `eval_causal_probe`, `eval_over_reliance`, `compute_metrics` |
| **Layer 5** | `examples/` | `examples/voxceleb/v1_icassp/run.sh` | `examples/voxceleb/v2/run.sh`, `examples/non_celebrity/v1/run.sh` |

---

## 4. Recommended Experimental Execution Plan on LUMI GPU Nodes (Next Phase)

1. **Pillar 1 (CPU / existing caches — immediate):** Run `examples/voxceleb/v2/run.sh --stage 1 --stop-stage 2` on full 37,611 Vox1-O trials (plus expanded T2 acoustic blocks and verdict-only ablation for `explanation_channel_cllr`).
2. **Pillar 2 (GPU inference — 2–3 Audio-LLMs):** Generate real responses for Qwen3-Omni, Qwen2-Audio, and Audio-Flamingo-3 on `stage3_packets.jsonl` (~1,200–2,400 balanced near/far-threshold packets) and score via `spkreasoner.bin.eval_interventions score`.
3. **Pillar 3 (GPU activation extraction + hooks — Vox1-O + VCTK minimal pairs):** Capture prefill audio-token states across decoder layers (`DecoderHookController.attach_capture`), run `spkreasoner.bin.eval_causal_probe` per layer, then run live minimal-pair patching & LEACE erasure measuring behavioral verdict/rationale flips + WER/PPL controls.
4. **Pillar 4 (Human study):** Run a formal participant-level power analysis (3 raters are insufficient for population-level human generalization), export separated participant-packet vs locked answer-key JSON files via `spkreasoner.bin.eval_over_reliance sample` (≥300 items, ≥50% errors, 3+ arms including length/uncertainty-matched controls) with materialized blinded WAVs, and score via `spkreasoner.bin.eval_over_reliance score`.
