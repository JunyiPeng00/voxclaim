#!/usr/bin/env bash
# WeSpeaker-style multi-stage driver for VoxCeleb1-O CSL 2.0 experiments.
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$RECIPE_DIR/../../.." && pwd -P)
DEFAULT_FROZEN="$REPO_ROOT/outputs"
if [ ! -d "$DEFAULT_FROZEN" ] && [ -d "$REPO_ROOT/../spkreasoner/outputs" ]; then
  DEFAULT_FROZEN=$(cd -- "$REPO_ROOT/../spkreasoner/outputs" && pwd -P)
fi

stage=0
stop_stage=5
dry_run=false
config="$RECIPE_DIR/conf/csl2_vox1o.yaml"
frozen_outputs="$DEFAULT_FROZEN"
exp_dir="$REPO_ROOT/outputs_v2/voxceleb_v2"
seed=606060
max_trials=""
admissible_thresh_low=-2.5
admissible_thresh_high=2.5

help_message="Usage: $0 [--stage 0] [--stop-stage 5] [--dry-run true|false] [--config PATH] [--frozen-outputs DIR] [--exp-dir DIR] [--seed 606060]"
# shellcheck source=local/parse_options.sh
. "$RECIPE_DIR/local/parse_options.sh"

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
  echo "=== Stage 0: Environment & dependency check ==="
  run_cmd python3 "$REPO_ROOT/tools/check_missing.py"
fi

if [ "$stage" -le 1 ] && [ "$stop_stage" -ge 1 ]; then
  echo "=== Stage 1: ICASSP->CSL errata & exact interpolated EER / PAV C_llr audit ==="
  run_cmd python3 -m spkreasoner.bin.run_errata \
    --frozen-outputs "$frozen_outputs" \
    --out "$exp_dir/stage1_errata.json"
fi

if [ "$stage" -le 2 ] && [ "$stop_stage" -ge 2 ]; then
  echo "=== Stage 2: Pillar 1 operational verbalizability gap (dual-endpoint speaker-disjoint CV) ==="
  extra_args=()
  if [ -n "$max_trials" ]; then
    extra_args+=(--max-trials "$max_trials")
  fi
  run_cmd python3 -m spkreasoner.bin.eval_pillar1 \
    --lrs-jsonl "$frozen_outputs/system2/b1_trial_lrs.jsonl" \
    --t1-cache-jsonl "$frozen_outputs/verbalizability_vox1o_pitchfix/cache/t1.jsonl" \
    --backends logistic hist_gbdt mlp \
    --n-splits 5 \
    --seed "$seed" \
    --out-json "$exp_dir/stage2_pillar1.json" \
    "${extra_args[@]}"
fi

if [ "$stage" -le 3 ] && [ "$stop_stage" -ge 3 ]; then
  echo "=== Stage 3: Pillar 2 positivity-aware orthogonal counterfactual interventions ==="
  run_cmd python3 -m spkreasoner.bin.eval_interventions build \
    --trials-jsonl "$exp_dir/p2_trials.jsonl" \
    --out-jsonl "$exp_dir/stage3_packets.jsonl" \
    --admissible-threshold-range "$admissible_thresh_low" "$admissible_thresh_high" \
    --seed "$seed"
fi

if [ "$stage" -le 4 ] && [ "$stop_stage" -ge 4 ]; then
  echo "=== Stage 4: Pillar 3 leak-free out-of-sample LEACE + Online MDL causal probes ==="
  run_cmd python3 -m spkreasoner.bin.eval_causal_probe \
    --npz "$exp_dir/p3_decoder_reps.npz" \
    --test-fraction 0.30 \
    --nonlinear-backend rbf_svc \
    --seed "$seed" \
    --out-json "$exp_dir/stage4_causal_probe.json"
fi

if [ "$stage" -le 5 ] && [ "$stop_stage" -ge 5 ]; then
  echo "=== Stage 5: Stratified randomized Over-Reliance RCT packet export ==="
  run_cmd python3 -m spkreasoner.bin.eval_over_reliance sample \
    --trials-jsonl "$exp_dir/p5_base_trials.jsonl" \
    --out-json "$exp_dir/stage5_over_reliance_study.json" \
    --n-total 300 \
    --error-min-fraction 0.50 \
    --n-raters 3 \
    --randomize-conditions verdict_only reference_traceable audio_llm_fabricated \
    --strict-blinding \
    --seed "$seed"
fi
