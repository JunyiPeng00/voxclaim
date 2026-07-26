#!/usr/bin/env bash

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
singularity shell "$SIF" <<'EOF'
exit
EOF

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  encoder_probe_retrain_node.sh --mode gate|smoke|train|full --encoder NAME [options]

Options:
  --out-dir DIR                 Default: outputs/encoder_probe_retrain
  --batch-size N                Local per-GPU train batch
  --speakers-per-batch N        Speaker-balanced P
  --utterances-per-speaker N    Speaker-balanced K
  --epochs N                    Default: 15, smoke default: 2
  --epoch-iter-override N       Smoke-only small epoch length
  --learning-rate F             Initial LR. Default: 0.1
  --final-lr F                  Final LR. Default: 0.005
  --optimizer NAME              sgd|adamw. Default: sgd
  --weight-decay F              Default: 1e-7
  --warm-up-epoch N             Warmup epochs. Default: 3
  --aam-margin F                Target AAM margin. Default: 0.2
  --initial-margin F            Initial AAM margin. Default: 0.0
  --aam-scale F                 AAM scale. Default: 32
  --num-avg N                   Final checkpoint average count. Default: 3
  --scale-ratio F               LR scheduler scale ratio. Default: 1
  --random-chunk-samples N      Default: 48000
  --aug-prob F                  Default: 0.6
  --num-workers N               Train-online DataLoader workers per rank. Default: 6
  --prefetch-factor N           Train-online DataLoader prefetch factor. Default: 4
  --distributed-backend NAME    gloo|nccl. Default: gloo
  --master-port N               Default: 29670
  --embed-batch-size N          Default: 8
  --save-every N                Mid-epoch checkpoint interval. Default: 100
EOF
}

MODE=""
ENCODER=""
PROJECT_ROOT="${PROJECT_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
VOXPROFILE_DEPS="${VOXPROFILE_DEPS:-/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/outputs/encoder_probe_retrain}"
BATCH_SIZE="${BATCH_SIZE:-}"
SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-}"
UTTERANCES_PER_SPEAKER="${UTTERANCES_PER_SPEAKER:-4}"
EPOCHS="${EPOCHS:-}"
EPOCH_ITER_OVERRIDE="${EPOCH_ITER_OVERRIDE:-}"
LEARNING_RATE="${LEARNING_RATE:-0.1}"
FINAL_LR="${FINAL_LR:-0.005}"
OPTIMIZER="${OPTIMIZER:-sgd}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-7}"
WARM_UP_EPOCH="${WARM_UP_EPOCH:-3}"
AAM_MARGIN="${AAM_MARGIN:-0.2}"
INITIAL_MARGIN="${INITIAL_MARGIN:-0.0}"
AAM_SCALE="${AAM_SCALE:-32}"
NUM_AVG="${NUM_AVG:-3}"
SCALE_RATIO="${SCALE_RATIO:-1}"
RANDOM_CHUNK_SAMPLES="${RANDOM_CHUNK_SAMPLES:-48000}"
AUG_PROB="${AUG_PROB:-0.6}"
NUM_WORKERS="${NUM_WORKERS:-6}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
DISTRIBUTED_BACKEND="${DISTRIBUTED_BACKEND:-gloo}"
MASTER_PORT="${MASTER_PORT:-29670}"
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-8}"
PYTHON_BIN="${PYTHON_BIN:-/user-software/venv/pytorch/bin/python}"
LOG_EVERY="${LOG_EVERY:-}"
SAVE_EVERY="${SAVE_EVERY:-100}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --encoder) ENCODER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --speakers-per-batch) SPEAKERS_PER_BATCH="$2"; shift 2 ;;
    --utterances-per-speaker) UTTERANCES_PER_SPEAKER="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --epoch-iter-override) EPOCH_ITER_OVERRIDE="$2"; shift 2 ;;
    --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
    --final-lr) FINAL_LR="$2"; shift 2 ;;
    --optimizer) OPTIMIZER="$2"; shift 2 ;;
    --weight-decay) WEIGHT_DECAY="$2"; shift 2 ;;
    --warm-up-epoch) WARM_UP_EPOCH="$2"; shift 2 ;;
    --aam-margin) AAM_MARGIN="$2"; shift 2 ;;
    --initial-margin) INITIAL_MARGIN="$2"; shift 2 ;;
    --aam-scale) AAM_SCALE="$2"; shift 2 ;;
    --num-avg) NUM_AVG="$2"; shift 2 ;;
    --scale-ratio) SCALE_RATIO="$2"; shift 2 ;;
    --random-chunk-samples) RANDOM_CHUNK_SAMPLES="$2"; shift 2 ;;
    --aug-prob) AUG_PROB="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --prefetch-factor) PREFETCH_FACTOR="$2"; shift 2 ;;
    --distributed-backend) DISTRIBUTED_BACKEND="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --embed-batch-size) EMBED_BATCH_SIZE="$2"; shift 2 ;;
    --log-every) LOG_EVERY="$2"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${MODE}" || -z "${ENCODER}" ]]; then
  usage
  exit 2
fi

case "${ENCODER}" in
  qwen3_omni)
    BATCH_SIZE="${BATCH_SIZE:-96}"
    SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-24}"
    ;;
  salmonn)
    BATCH_SIZE="${BATCH_SIZE:-40}"
    SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-10}"
    ;;
  *)
    BATCH_SIZE="${BATCH_SIZE:-64}"
    SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-16}"
    ;;
esac

if [[ "${MODE}" == "smoke" ]]; then
  EPOCHS="${EPOCHS:-3}"
  EPOCH_ITER_OVERRIDE="${EPOCH_ITER_OVERRIDE:-100}"
  LOG_EVERY="${LOG_EVERY:-1}"
else
  EPOCHS="${EPOCHS:-15}"
  LOG_EVERY="${LOG_EVERY:-25}"
fi

mkdir -p "${OUT_DIR}/logs"

run_container() {
  local body="$1"
  singularity shell "$SIF" <<EOF
set -euo pipefail
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src:${VOXPROFILE_DEPS}:\${PYTHONPATH:-}"
export ENCODER_PROBE_CACHE_ROOT="\${SLURM_TMPDIR:-/tmp}/encoder_probe_retrain_${ENCODER}_\${SLURM_JOB_ID:-manual}_\${SLURM_STEP_ID:-step}"
export HOME="\${ENCODER_PROBE_CACHE_ROOT}/home"
export AITER_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/aiter"
export TRITON_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/torchinductor"
export MIOPEN_USER_DB_PATH="\${ENCODER_PROBE_CACHE_ROOT}/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/miopen-custom-cache"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMBA_DISABLE_JIT=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "\${HOME}" "\${AITER_CACHE_DIR}" "\${TRITON_CACHE_DIR}" "\${TORCHINDUCTOR_CACHE_DIR}" "\${MIOPEN_USER_DB_PATH}" "\${MIOPEN_CUSTOM_CACHE_DIR}" "${OUT_DIR}/logs"
${body}
EOF
}

train_body() {
  local extra_args=""
  if [[ -n "${EPOCH_ITER_OVERRIDE}" ]]; then
    extra_args="${extra_args} --epoch-iter-override ${EPOCH_ITER_OVERRIDE}"
  fi
  cat <<EOF
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT}"
export WORLD_SIZE=8
echo "=== ${ENCODER} train-online ${MODE} start \$(date -Is) node=\${SLURM_NODELIST:-unknown} ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_${MODE}_controller.log"
set +e
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
  env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \\
    ROCR_VISIBLE_DEVICES=\${gpu} RANK=\${gpu} LOCAL_RANK=0 \\
    "${PYTHON_BIN}" -m spkreasoner.encoder_probe.train_score train-online \\
      --encoder "${ENCODER}" \\
      --out-dir "${OUT_DIR}" \\
      --device cuda:0 \\
      --distributed-backend "${DISTRIBUTED_BACKEND}" \\
      --batch-size "${BATCH_SIZE}" \\
      --speakers-per-batch "${SPEAKERS_PER_BATCH}" \\
      --utterances-per-speaker "${UTTERANCES_PER_SPEAKER}" \\
      --epochs "${EPOCHS}" \\
      --random-chunk-samples "${RANDOM_CHUNK_SAMPLES}" \\
      --aug-prob "${AUG_PROB}" \\
      --num-workers "${NUM_WORKERS}" \\
      --prefetch-factor "${PREFETCH_FACTOR}" \\
      --optimizer "${OPTIMIZER}" \\
      --learning-rate "${LEARNING_RATE}" \\
      --final-lr "${FINAL_LR}" \\
      --weight-decay "${WEIGHT_DECAY}" \\
      --warm-up-epoch "${WARM_UP_EPOCH}" \\
      --scale-ratio "${SCALE_RATIO}" \\
      --aam-margin "${AAM_MARGIN}" \\
      --initial-margin "${INITIAL_MARGIN}" \\
      --aam-scale "${AAM_SCALE}" \\
      --num-avg "${NUM_AVG}" \\
      --log-every "${LOG_EVERY}" \\
      --save-every "${SAVE_EVERY}" \\
      ${extra_args} \\
      > "${OUT_DIR}/logs/${ENCODER}_${MODE}_rank\${gpu}.log" 2>&1 &
  pids+=(\$!)
done
rc=0
for pid in "\${pids[@]}"; do
  if ! wait "\${pid}"; then
    rc=1
  fi
done
set -e
echo "=== ${ENCODER} train-online ${MODE} done rc=\${rc} \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_${MODE}_controller.log"
exit \${rc}
EOF
}

embed_score_body() {
  cat <<EOF
for split in vox1o vox2_cohort; do
  echo "=== ${ENCODER} embed \${split} start \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_full_controller.log"
  set +e
  pids=()
  for gpu in 0 1 2 3 4 5 6 7; do
    env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=\${gpu} \\
      "${PYTHON_BIN}" -m spkreasoner.encoder_probe.train_score embed-online \\
        --encoder "${ENCODER}" \\
        --out-dir "${OUT_DIR}" \\
        --split "\${split}" \\
        --shard-id "\${gpu}" \\
        --num-shards 8 \\
        --device cuda:0 \\
        --batch-size "${EMBED_BATCH_SIZE}" \\
        --cohort-utterances-per-speaker 10 \\
        > "${OUT_DIR}/logs/${ENCODER}_embed_\${split}_rank\${gpu}.log" 2>&1 &
    pids+=(\$!)
  done
  rc=0
  for pid in "\${pids[@]}"; do
    if ! wait "\${pid}"; then
      rc=1
    fi
  done
  set -e
  if [[ "\${rc}" -ne 0 ]]; then
    echo "embed \${split} failed rc=\${rc}" >&2
    exit "\${rc}"
  fi
done
env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=0 \\
  "${PYTHON_BIN}" -m spkreasoner.encoder_probe.train_score score-embeddings \\
    --encoder "${ENCODER}" \\
    --out-dir "${OUT_DIR}" \\
    > "${OUT_DIR}/logs/${ENCODER}_score_embeddings.log" 2>&1
EOF
}

case "${MODE}" in
  gate)
    run_container "\"${PYTHON_BIN}\" -m spkreasoner.encoder_probe.gate --encoder \"${ENCODER}\" --out-dir \"${OUT_DIR}\" --device cuda:0 --batch-size 32 --skip-encoder --force-reference"
    ;;
  smoke)
    run_container "$(train_body)"
    ;;
  train)
    run_container "$(train_body)"
    ;;
  full)
    run_container "$(train_body)"
    run_container "$(embed_score_body)"
    ;;
  *)
    echo "Unsupported mode: ${MODE}" >&2
    usage
    exit 2
    ;;
esac
