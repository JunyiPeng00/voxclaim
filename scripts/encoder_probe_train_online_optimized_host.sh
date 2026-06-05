#!/usr/bin/env bash

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
singularity shell $SIF <<'EOF'
exit
EOF

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  encoder_probe_train_online_optimized_host.sh --jobid JID --encoder NAME --batch-size N \
    --speakers-per-batch N --utterances-per-speaker N [--out-dir DIR] [--max-steps N] [--master-port N]
EOF
}

JOBID=""
ENCODER=""
BATCH_SIZE=""
SPEAKERS_PER_BATCH=""
UTTERANCES_PER_SPEAKER=""
OUT_DIR="/scratch/project_465002316/junyi/spkreasoner/outputs/encoder_probe_optimized"
MAX_STEPS="5000"
MASTER_PORT="29660"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobid) JOBID="$2"; shift 2 ;;
    --encoder) ENCODER="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --speakers-per-batch) SPEAKERS_PER_BATCH="$2"; shift 2 ;;
    --utterances-per-speaker) UTTERANCES_PER_SPEAKER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$JOBID" || -z "$ENCODER" || -z "$BATCH_SIZE" || -z "$SPEAKERS_PER_BATCH" || -z "$UTTERANCES_PER_SPEAKER" ]]; then
  usage
  exit 2
fi

PROJECT_ROOT="/scratch/project_465002316/junyi/spkreasoner"
PYTHON_BIN="/user-software/venv/pytorch/bin/python"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "$LOG_DIR"

REMOTE_SCRIPT="${LOG_DIR}/${ENCODER}_train_online_optimized_node.sh"
cat > "$REMOTE_SCRIPT" <<EOF
#!/usr/bin/env bash

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
singularity shell \$SIF <<'INNER_EOF'
exit
INNER_EOF

set -euo pipefail
taskset -pc 0-64 \$$ >/dev/null || true
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src:/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval:\${PYTHONPATH:-}"
export ENCODER_PROBE_CACHE_ROOT="/tmp/encoder_probe_${ENCODER}_optimized_\${SLURM_JOB_ID}_\${SLURM_STEP_ID:-step}"
export HOME="\$ENCODER_PROBE_CACHE_ROOT/home"
export AITER_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/aiter"
export TRITON_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/torchinductor"
export MIOPEN_USER_DB_PATH="\$ENCODER_PROBE_CACHE_ROOT/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/miopen-custom-cache"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
mkdir -p "\$HOME" "\$AITER_CACHE_DIR" "\$TRITON_CACHE_DIR" "\$TORCHINDUCTOR_CACHE_DIR" "\$MIOPEN_USER_DB_PATH" "\$MIOPEN_CUSTOM_CACHE_DIR" "$LOG_DIR"

export MASTER_ADDR=127.0.0.1
export MASTER_PORT="$MASTER_PORT"
export WORLD_SIZE=8

echo "=== ${ENCODER} optimized train-online start \$(date -Is) ===" > "$LOG_DIR/${ENCODER}_train_online_optimized_controller.log"
echo "frozen_encoder=true trainable=head_only out_dir=$OUT_DIR local_batch=$BATCH_SIZE global_batch=$((BATCH_SIZE * 8)) speakers_per_batch=$SPEAKERS_PER_BATCH utterances_per_speaker=$UTTERANCES_PER_SPEAKER aam_margin_start_degrees=9 aam_margin_target_rad=0.2 aam_margin_warmup_steps=1000" >> "$LOG_DIR/${ENCODER}_train_online_optimized_controller.log"

set +e
for gpu in 0 1 2 3 4 5 6 7; do
  env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \\
    ROCR_VISIBLE_DEVICES=\${gpu} RANK=\${gpu} LOCAL_RANK=0 \\
    singularity exec "\$SIF" "$PYTHON_BIN" \\
      -m spkreasoner.encoder_probe.train_score train-online \\
      --encoder "$ENCODER" \\
      --out-dir "$OUT_DIR" \\
      --device cuda:0 \\
      --distributed-backend gloo \\
      --batch-size "$BATCH_SIZE" \\
      --speakers-per-batch "$SPEAKERS_PER_BATCH" \\
      --utterances-per-speaker "$UTTERANCES_PER_SPEAKER" \\
      --max-steps "$MAX_STEPS" \\
      --random-chunk-samples 64000 \\
      --aug-prob 0.6 \\
      --aam-margin-start-degrees 9 \\
      --aam-margin-warmup-steps 1000 \\
      --log-every 10 \\
      --save-every 500 \\
      > "$LOG_DIR/${ENCODER}_train_online_optimized_rank\${gpu}.log" 2>&1 &
done
wait
rc=\$?
set -e

echo "=== ${ENCODER} optimized train-online done rc=\$rc \$(date -Is) ===" >> "$LOG_DIR/${ENCODER}_train_online_optimized_controller.log"
exit \$rc
EOF
chmod +x "$REMOTE_SCRIPT"

echo "launching encoder=$ENCODER jobid=$JOBID out_dir=$OUT_DIR"
/usr/bin/srun --overlap --jobid="$JOBID" -n1 bash "$REMOTE_SCRIPT"
