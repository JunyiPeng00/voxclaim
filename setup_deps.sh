#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Install ONLY the extra packages (beyond the container) into ./.deps/reasoner.
# RUN THIS INSIDE THE CONTAINER:
#   source env.sh && singularity shell $SIF
#   # inside:
#   source env.sh
#   bash setup_deps.sh
#
# Workflow to keep the overlay minimal ("extras only"):
#   1) python3 scripts/check_missing.py   # prints which candidates are NOT in the container
#   2) put only the MISSING ones into requirements-extra.txt
#   3) bash setup_deps.sh
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$( cd "$( dirname "${BASH_SOURCE[0]:-$0}" )" && pwd )"
TARGET="$ROOT/.deps/reasoner"
REQ="$ROOT/requirements-extra.txt"

if ! python3 -c 'import torch' 2>/dev/null; then
  echo "[setup_deps] torch not importable — are you INSIDE the singularity container?" >&2
  exit 1
fi
if [ ! -s "$REQ" ]; then
  echo "[setup_deps] $REQ is empty. Run scripts/check_missing.py first, then list only missing pkgs." >&2
  exit 1
fi

mkdir -p "$TARGET"
# --target keeps the overlay self-contained; container site-packages stay untouched.
python3 -m pip install --no-cache-dir --no-build-isolation --target="$TARGET" -r "$REQ"

echo "[setup_deps] installed extras into $TARGET"
echo "[setup_deps] verify with: PYTHONPATH=$TARGET:\$PYTHONPATH python3 scripts/check_missing.py"
