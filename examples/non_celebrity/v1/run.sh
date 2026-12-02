#!/usr/bin/env bash
# WeSpeaker-style recipe template for non-celebrity corpora (Kaldi wav.scp / TSV / JSONL).
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$RECIPE_DIR/../../.." && pwd -P)

stage=0
stop_stage=1
dry_run=false
scores_file="$RECIPE_DIR/data/scores.txt"
out_json="$REPO_ROOT/outputs_v2/non_celebrity_v1/metrics.json"

# shellcheck source=../../voxceleb/v2/local/parse_options.sh
. "$REPO_ROOT/examples/voxceleb/v2/local/parse_options.sh"

run_cmd() {
  if [ "$dry_run" = "true" ] || [ "$dry_run" = "1" ]; then
    printf '[DRY-RUN] %s\n' "$*"
  else
    "$@"
  fi
}

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [ "$stage" -le 0 ] && [ "$stop_stage" -ge 0 ]; then
  echo "=== Stage 0: Dependency diagnostic ==="
  run_cmd python3 "$REPO_ROOT/tools/check_missing.py"
fi

if [ "$stage" -le 1 ] && [ "$stop_stage" -ge 1 ]; then
  echo "=== Stage 1: Compute exact interpolated EER, tie-grouped minDCF, and PAV C_llr ==="
  run_cmd python3 -m spkreasoner.bin.compute_metrics \
    --scores "$scores_file" \
    --out-json "$out_json"
fi
