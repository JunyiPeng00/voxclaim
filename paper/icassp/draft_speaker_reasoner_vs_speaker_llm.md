# DRAFT — "Speaker Reasoner vs Speaker LLM" contrast (Intro / Related Work)

> Status: DRAFT fragment for the ICASSP paper. Not on the writing critical path yet ("experiments first").
> English (manuscript language). Grounded in `paper/related_work_positioning.md` (locked) + the iron law +
> the verbalizability headline. Numbers are FINAL substrate / B1-verified; re-verify at drafting (IRON RULE).
> Closest neighbors to cite: Audio-Maestro (2510.11454), SpeakerSleuth (2601.04029), ExPO (ma2025expo, IEEE SPL 2025).
> NOTE: the earlier "PhiNet (arXiv 2604.01590)" cite was FABRICATED (hallucinated id) — purged 2026-06-05. Real
> closest phonetic-interpretable-SV neighbor = ExPO. Re-verify ALL arXiv ids/DOIs here at drafting (IRON RULE);
> one was already fake, so do not trust the rest unchecked.

---

## Core distinction (one paragraph)

Recent *speaker LLMs* cast speaker tasks — identification, verification, attribute description — as direct
generation: audio (or a speaker embedding) is fed to a large audio-language model that emits the answer as a
token. Perception, decision, and (any) explanation are entangled in one network: the model judges with its ears.
We take the opposite stance. Our **Speaker Reasoner** enforces a strict division of labor — *perception by
deterministic comparator tools, the graded same/different decision by a calibrated likelihood-ratio (LR) fusion
head, and natural-language explanation by an audio-LLM that narrates the tool evidence only.* The audio-LLM hears
the enrolment and test recordings, but it never produces attribute values, never produces the verdict or the
score, and makes no perceptual claims about what it heard — it hears, but it does not judge with its ears.

## Why this is not "a speaker LLM with extra steps"

The separation is not stylistic; it is forced by two findings that undercut the speaker-LLM premise itself.

1. **Most of speaker identity is un-nameable.** On VoxCeleb1-O (SV-full + AS-Norm) with operationally-calibrated
   metrics, nameable demographic attributes and forensic-phonetic style together reach only ~18% EER and are
   near-chance at the operating point (minDCF≈0.99, Cllr≈0.57), while the full embedding reaches 1.16% EER and the
   residual orthogonal to all named directions reaches 4.59% EER alone. In the calibrated fusion head the residual
   tier carries essentially the entire decision (fusion weight ≈0.98 on the residual; ≈0 on categorical traits).
   Verification discriminability therefore lives in a residual that *cannot be put into words* — so asking an LLM
   to perceive and verbalize identity is asking it to articulate what is, by construction, largely un-nameable.

2. **The audio-LLM encoder discards speaker detail.** [Encoder-probe result — pending; expected: across open
   audio-LLM encoders, a frozen-encoder + MHFA + SV head trails the WavLM-MHFA backbone (1.16% EER), localizing
   the speaker-information bottleneck in the speaker-invariant encoder rather than in downstream reasoning.] A
   speaker LLM is thus weak precisely where it must be strong.

Rather than treat these as limitations to engineer around, we turn them into the method: do not let the LLM
perceive or decide; let it *orchestrate and explain* calibrated tools. Perception authority stays in the tools,
the decision stays in a calibrated head reported with proper forensic metrics (LR/Cllr), and a faithfulness
verifier (verify_trace) checks that every cited number traces to a tool and that the stated verdict matches the
head. The trace then says *which tier — usually the residual — made the call*, and surfaces the nearest residual
exemplar. Audio is switched on for the LLM only to support the "examiner who listened" narrative; the substantive
verdict is deterministic, and the controlled audio-off vs audio-on budget comparison (System 1 vs System 2) is
deferred to the journal extension to demonstrate empirically that audio adds narrative, not decision.

## Honest positioning

The Speaker Reasoner does **not** beat the dual-encoder backbone (3-tier fusion ≈ full embedding, 1.16% EER). The
contribution is not accuracy but **interpretability + calibration + verifiable reasoning** welded to a
verbalizability budget — the combination none of the neighbors synthesize.

## Differentiation table (for Related Work)

| Line of work | Locus of perception / decision | Our difference |
|---|---|---|
| Speaker LLMs that self-perceive **and** self-decide (e.g. Audio-Maestro, SpeakerSleuth) | LLM perceives **and** decides | Perception → calibrated tools; decision → calibrated LR head; LLM only orchestrates + explains; faithfulness-verified trace |
| Phonetically-interpretable SV (ExPO, ma2025expo, IEEE SPL 2025) | Interpretable *via phonetics* | We show phonetics is near-chance at the operating point and the **residual** carries verification; add LR-fusion reasoner + audio-LLM orchestration + verbalizability budget + faithfulness verification + residual exemplars (ExPO has none) |
| Embedding-probing / residual-information studies | Diagnostic probes (leakage, nuisance) | We measure the **operational SV discriminability budget** (named vs residual) with calibrated LR/Cllr, and build a reasoner on top |

## One-liner (for abstract / intro punch)

> Where a speaker LLM judges with its ears, our Speaker Reasoner hears but does not decide with them: perception
> stays in calibrated tools, the verdict in a calibrated likelihood-ratio head, and the LLM only narrates a
> faithfulness-verified forensic trace that points to the un-nameable residual carrying the decision.

---

### Drafting TODO
- [ ] Fill the encoder-probe sentence with the actual GREEN/YELLOW/RED numbers once it reports.
- [ ] Read ExPO (ma2025expo, IEEE SPL 2025) and tighten the one-line contrast to the exact boundary.
- [ ] Re-verify all EER/minDCF/Cllr/weights against the final tables at drafting (IRON RULE).
- [ ] Add citations (Brümmer Cllr, forensic-LR landmarks, Audio-Maestro/SpeakerSleuth/ExPO) per related_work_positioning.md §6 — and re-verify every arXiv id/DOI (PhiNet was fabricated).
