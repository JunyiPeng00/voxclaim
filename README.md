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

## Layout
```
env.sh              # load modules + SIF + PYTHONPATH + runtime env
setup_deps.sh       # pip --target install extras into .deps/reasoner (run inside container)
requirements-extra.txt  # extras only (keep minimal)
scripts/check_missing.py # report which candidate pkgs are missing from the container
configs/paths.yaml  # external read-only voxprofile inputs
src/spkreasoner/    # package source
memory/             # project memory (single source of truth)
outputs/            # local artifacts (gitignored)
```
