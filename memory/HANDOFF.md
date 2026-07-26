# SESSION HANDOFF — Final ICASSP Closeout

Last updated: 2026-07-25.

## Phase and outcome

All experiments are **DONE GREEN**, frozen, and complete. There are no experiment gates, pending reruns, or active jobs. The only remaining phase is ICASSP paper finalization plus independent repository hygiene; no further scientific computation is needed.

## Frozen headline results

- **Budget:** W2V-BERT full/residual EER is **0.229/1.965%**; WavLM full/residual EER is **1.165/4.586%**.
- **Fusion and System0:** all-tier W2V-BERT is **0.269% EER**, Cllr **0.066908**, with normalized T1/T2/T3 weights **[0.20, 0.19, 0.61]**. T3-only is **0.229% EER**, Cllr **0.057662**, and dominates every reported cascade.
- **Full dissociation:** audio-on and audio-off each contain **37,611 trials**. Audio-on has **82.0%** grounded content, **91.5%** perceptual claims, **3.7%** different-speaker false-same claims, and **8.3%** hard-trial false-same claims. Audio-off has zero grounded content and **0.24%** perceptual claims.
- **Encoder probe:** every frozen encoder retains recoverable speaker identity; Qwen3-Omni is strongest at **1.11% VoxCeleb1-O EER**. The mechanism conclusion is a **readout/interface bottleneck**, not a speaker-invariant or near-chance encoder.

## Canonical evidence

- Budget, fusion, T3, and System0: `outputs/verbalizability_w2vbert/k10_fusion_refit/report_k10_refit.md`
- Full dissociation: `outputs/system2/dissociation_full/dissociation_metrics.json`
- Encoder-probe conclusion and values: `paper/icassp/e5_extended.tex`

These artifacts are read-only. Do not replace their supported claims with historical pilot values or unsupported polarity counts.

## Current worktrees

- Main repository: `/scratch/project_465002316/junyi/spkreasoner`, branch `master`; paper finalization and main-repository hygiene.
- System 2 bytes are consolidated in main at `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner`; branch `system2` remains an archive ref; audited sibling-worktree removal and scoped main commits are still pending.
- Encoder-optimization bytes are consolidated in main at `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner`; branch `encoder-probe-opt` remains an archive ref; audited sibling-worktree removal and scoped main commits are still pending.

## Ordered remaining work

1. Reconcile manuscript numbers and claims against the frozen evidence above.
2. Finish offline verification of bibliography metadata.
3. Establish a verified TeX build on a non-login node and fit a four-page body plus one references-only page.
4. Commit only the intended, scoped changes on `master` and in the `system2` worktree.
5. Obtain a final independent audit.
6. Leave author and funding placeholders for the Principal to complete.

The final-state refresh of `docs/TODO.md` and this handoff is complete.

## Do not touch

- Do not launch GPU or other experiment jobs; closeout work is CPU-only.
- Do not rerun experiments, reinterpret frozen outcomes, or modify anything under `outputs/`.
- Treat scientific artifacts and external repositories as read-only.
- Do not introduce a new experiment, research direction, venue decision, resource request, or unsupported number.
- Make project changes only in the consolidated main tree at `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner`.
- Author names and funding text are exclusively the Principal's responsibility.
