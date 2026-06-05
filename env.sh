#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# spkreasoner environment loader (LUMI / ROCm / singularity)
#
# Pattern (mirrors the speaker-card `.deps` overlay):
#   * the LUMI PyTorch singularity container provides torch/rocm/python-3.12
#   * we add ONLY extra packages into ./.deps/reasoner via `pip --target`
#     (see setup_deps.sh) and layer them on top with PYTHONPATH.
#
# Usage:
#   # 1) OUTSIDE the container (login or compute node): load modules + SIF
#   source env.sh
#   # 2) enter the container (host env, incl. PYTHONPATH, is inherited)
#   singularity shell $SIF
#   # 3) (optional) re-source inside if any var was stripped
#   source env.sh
# ---------------------------------------------------------------------------

# Resolve repo root regardless of where this is sourced from.
SPKR_SRC="${BASH_SOURCE[0]:-$0}"
export SPKREASONER_ROOT="$( cd "$( dirname "$SPKR_SRC" )" && pwd )"

# Detect whether we are already inside the singularity container.
_in_container=0
if [ -n "${SINGULARITY_CONTAINER:-}${SINGULARITY_NAME:-}${APPTAINER_CONTAINER:-}" ]; then
  _in_container=1
fi

# --- Modules + container image: only OUTSIDE the container, only if Lmod present
if [ "$_in_container" -eq 0 ] && command -v module >/dev/null 2>&1; then
  module purge
  module load LUMI
  module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827
  # The PyTorch module exports $SIF (some older modules use $SIFPYTORCH).
  if [ -z "${SIF:-}" ] && [ -n "${SIFPYTORCH:-}" ]; then export SIF="$SIFPYTORCH"; fi
  if [ -z "${SIF:-}" ]; then
    echo "[env.sh] WARNING: \$SIF not set by module; set it manually before 'singularity shell \$SIF'." >&2
  fi
fi

# --- Local extra-package overlay + source tree (always)
# Standardized on the PyTorch/2.7.1 container (2026-06-04). The 2.7.1 image already
# ships torch/transformers(4.57.6)/numpy/scipy/sklearn/lmdb/librosa/soundfile/numba/etc.,
# so the clean overlay `.deps/asr` carries ONLY what 2.7.1 lacks: qwen_asr + parselmouth + loralib.
# (Do NOT use the old `.deps/reasoner`: it was built against the 2.6.0 image and its numpy 2.4.6
#  shadows the 2.7.1 container numpy and breaks `import torch`.)
export PYTHONPATH="$SPKREASONER_ROOT/.deps/asr:$SPKREASONER_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# --- Caches kept inside the project (avoid polluting $HOME quota)
export HF_HOME="${HF_HOME:-$SPKREASONER_ROOT/.cache/hf}"
export TORCH_HOME="${TORCH_HOME:-$SPKREASONER_ROOT/.cache/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$SPKREASONER_ROOT/.cache/pip}"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" 2>/dev/null || true

# --- ROCm / MIOpen runtime (per-job DB to avoid lock contention on LUMI)
export MIOPEN_USER_DB_PATH="/tmp/${USER}-miopen-${SLURM_JOB_ID:-nojob}"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-2}"
export USE_FLASH_ATTENTION="${USE_FLASH_ATTENTION:-0}"
mkdir -p "$MIOPEN_USER_DB_PATH" 2>/dev/null || true

# --- Secrets (gitignored; never commit). See secrets.env.example.
if [ -f "$SPKREASONER_ROOT/secrets.env" ]; then
  set -a; source "$SPKREASONER_ROOT/secrets.env"; set +a
fi

echo "[env.sh] SPKREASONER_ROOT=$SPKREASONER_ROOT  in_container=$_in_container  SIF=${SIF:-<unset>}"
