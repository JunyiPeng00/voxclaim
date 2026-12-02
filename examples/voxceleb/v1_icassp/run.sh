#!/usr/bin/env bash
# WeSpeaker-style multi-stage driver for the decoupled ICASSP v1 (VoxClaim) reproduction & data-parity suite.
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$RECIPE_DIR/../../.." && pwd -P)
DEFAULT_FROZEN="$REPO_ROOT/outputs"
if [ ! -d "$DEFAULT_FROZEN" ] && [ -d "$REPO_ROOT/../spkreasoner/outputs" ]; then
  DEFAULT_FROZEN=$(cd -- "$REPO_ROOT/../spkreasoner/outputs" && pwd -P)
fi

stage=0
stop_stage=4
dry_run=false
config="$RECIPE_DIR/conf/icassp_vox1o.yaml"
frozen_outputs="$DEFAULT_FROZEN"
exp_dir="$REPO_ROOT/outputs_v2/voxceleb_v1_icassp"
max_traces=""

help_message="Usage: $0 [--stage 0] [--stop-stage 4] [--dry-run true|false] [--config PATH] [--frozen-outputs DIR] [--exp-dir DIR]"
# shellcheck source=../v2/local/parse_options.sh
. "$REPO_ROOT/examples/voxceleb/v2/local/parse_options.sh"

run_cmd() {
  if [ "$dry_run" = "true" ] || [ "$dry_run" = "1" ]; then
    printf '[DRY-RUN] %s\n' "$*"
  else
    printf '[RUN] %s\n' "$*"
    "$@"
  fi
}

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [ "$stage" -le 0 ] && [ "$stop_stage" -ge 0 ]; then
  echo "=== Stage 0 (ICASSP v1): Environment & dependency diagnostic ==="
  run_cmd python3 "$REPO_ROOT/tools/check_missing.py"
fi

if [ "$stage" -le 1 ] && [ "$stop_stage" -ge 1 ]; then
  echo "=== Stage 1 (ICASSP v1): B1 7-mask calibration parity, strict trace verification, E4 & E5 parity ==="
  extra_args=()
  if [ -n "$max_traces" ]; then
    extra_args+=(--max-traces "$max_traces")
  fi
  run_cmd python3 -m spkreasoner.bin.eval_v1_icassp \
    --frozen-outputs "$frozen_outputs" \
    --out-json "$exp_dir/stage1_v1_parity.json" \
    "${extra_args[@]}"
fi

if [ "$stage" -le 2 ] && [ "$stop_stage" -ge 2 ]; then
  echo "=== Stage 2 (ICASSP v1): Exact interpolated EER & PAV C_llr errata audit ==="
  run_cmd python3 -m spkreasoner.bin.run_errata \
    --frozen-outputs "$frozen_outputs" \
    --out "$exp_dir/stage2_icassp_errata.json"
fi

if [ "$stage" -le 3 ] && [ "$stop_stage" -ge 3 ]; then
  echo "=== Stage 3 (ICASSP v1): Full-mask B1 score metrics via shared spkreasoner.bin.compute_metrics ==="
  run_cmd python3 -m spkreasoner.bin.compute_metrics \
    --scores "$frozen_outputs/system2/b1_trial_lrs.jsonl" \
    --score-key fused_log_lr_full \
    --label-key label \
    --out-json "$exp_dir/stage3_b1_full_metrics.json"
fi

if [ "$stage" -le 4 ] && [ "$stop_stage" -ge 4 ]; then
  echo "=== Stage 4 (ICASSP v1): E5 per-layer encoder probe summary (read-only on frozen outputs) ==="
  run_cmd python3 -m spkreasoner.encoder_probe.perlayer summarize \
    --out-dir "$frozen_outputs/encoder_probe_perlayer" \
    --summary-dir "$exp_dir/stage4_perlayer_summary"
fi
