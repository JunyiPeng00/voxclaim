# spkreasoner

Standalone, **evidence-grounded interpretable speaker reasoner** (forensic-style).
Independent codebase/env from SpeakerCard-1M (`spktag/voxprofile`); it consumes that
project's manifests/checkpoints as **external read-only inputs** (`configs/paths.yaml`)
and imports none of its code.

## What it is (Part 1 design)
A 3-tier evidence reasoner over a frozen speaker representation:
- **T1 categorical traits** (gender/age/accent/pitch) — fully verbalizable.
- **T2 phonetic style** (voice-quality 25-dim + F0 dynamics + …) — forensic phonetics.
- **T3 residual signature** — the un-nameable part of the embedding (orthogonal residual),
  explained by nearest exemplar/prototype, not by caption.

Each tier emits a **calibrated likelihood ratio**; a deterministic head fuses them
(reported with **Cllr**) into a graded strength-of-evidence verdict.

**Division of labour (locked):**
- *Perception* → acoustic tools/probes (never the LLM).
- *Decision / calibrated score* → deterministic LR-fusion head.
- *Orchestration + explanation* → the **LLM** (audio-LLM agent, MiMo): plan which probes
  to query, cross-examine, write the forensic-report trace, render strength-of-evidence
  wording. A faithfulness verifier enforces that the LLM's stated decision matches the
  evidence and that asserted values come from tools, not the LLM's ears.

> Rationale lives in `spktag/voxprofile/memory/project-speaker-reasoner.md`.

## Environment (LUMI / ROCm / singularity)
Local overlay pattern (only extra packages on top of the container, like speaker-card's `.deps`):

```bash
# 1) load modules + container image, set PYTHONPATH/caches
source env.sh
# 2) enter the container (host env is inherited)
singularity shell $SIF
# 3) inside the container, re-source and install extras ONCE
source env.sh
python3 scripts/check_missing.py            # see what's already in the container
#   -> put only the MISSING pkgs into requirements-extra.txt
bash setup_deps.sh                          # installs into ./.deps/reasoner (gitignored)
```

`env.sh` loads `PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827`, sets `$SIF`,
layers `./.deps/reasoner` + `./src` onto `PYTHONPATH`, points caches into the repo, and
sources `secrets.env` (gitignored; see `secrets.env.example`).

## Layout (Strict 5-Layer WeSpeaker-Aligned Architecture)
```
configs/paths.yaml              # Sole external path authority (read-only voxprofile inputs)
src/spkreasoner/                # Core Python library (strict acyclic DAG; never imports examples/ or tools/)
  core/ & utils/                # Layer 0: atomic I/O, paths, calibration, exact EER/minDCF/PAV Cllr, residual, scores, traits
  dataset/ & features/          # Layer 1: Kaldi/TSV/JSONL AudioManifestResolver (anti-aliased), T1/T2/T3 feature decomposition
  models/ & encoder_probe/      # Layer 2: lazy torch models facade, adapters, SVHead, checkpoints, per-layer & causal LEACE/MDL hooks
  eval/ & system2/              # Layer 3: pure E4 dissociation grounding, strict verifier, Pillar 1/2 engines, Over-Reliance RCT
  bin/                          # Layer 4: unified CLI entrypoints shared by ICASSP v1 and CSL 2.0 recipes
examples/                       # Layer 5: Multi-stage WeSpeaker-style recipes (--stage / --stop-stage)
  voxceleb/v1/                  # Legacy VoxCeleb v1 scaffold (contract-pinned)
  voxceleb/v1_icassp/           # Decoupled ICASSP v1 (VoxClaim) reproduction & frozen data-parity recipe
  voxceleb/v2/                  # CSL 2.0 journal 6-stage VoxCeleb1-O recipe (reuses Layers 0-4)
  non_celebrity/v1/             # Zero-code-change template for non-celebrity corpora (VCTK, CNCeleb, forensic)
docs/csl2_research_design.md    # CSL 2.0 scientific problem statement, RQ1-RQ4, hypotheses, and component reuse matrix
tools/                          # Repo-level utilities (check_missing.py)
tests/                          # Unit, regression, layer-DAG, and reorganization contract tests
```
