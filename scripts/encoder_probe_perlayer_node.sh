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
  encoder_probe_perlayer_node.sh --encoder NAME [options]

Options:
  --out-dir DIR                 Default: outputs/encoder_probe_perlayer
  --embed-batch-size N          Default: encoder-specific
  --num-shards N                Default: 8
  --top-n N                     Default: 300
  --python-bin PATH             Default: /user-software/venv/pytorch/bin/python
EOF
}

ENCODER=""
PROJECT_ROOT="${PROJECT_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
VOXPROFILE_DEPS="${VOXPROFILE_DEPS:-/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/outputs/encoder_probe_perlayer}"
PYTHON_BIN="${PYTHON_BIN:-/user-software/venv/pytorch/bin/python}"
NUM_SHARDS="${NUM_SHARDS:-8}"
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-}"
TOP_N="${TOP_N:-300}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --encoder) ENCODER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --embed-batch-size) EMBED_BATCH_SIZE="$2"; shift 2 ;;
    --num-shards) NUM_SHARDS="$2"; shift 2 ;;
    --top-n) TOP_N="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${ENCODER}" ]]; then
  usage
  exit 2
fi

case "${ENCODER}" in
  qwen3_omni)
    EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-1}"
    EXPECTED_LAYERS=32
    ;;
  qwen2_audio|audio_flamingo_3|salmonn)
    EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-4}"
    EXPECTED_LAYERS=33
    ;;
  *)
    echo "Unsupported ENCODER=${ENCODER}" >&2
    exit 2
    ;;
esac

mkdir -p "${OUT_DIR}/logs"

run_container() {
  local body="$1"
  singularity shell $SIF <<EOF
set -euo pipefail
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src:${VOXPROFILE_DEPS}:\${PYTHONPATH:-}"
export ENCODER_PROBE_CACHE_ROOT="\${SLURM_TMPDIR:-/tmp}/encoder_probe_perlayer_${ENCODER}_\${SLURM_JOB_ID:-manual}_\${SLURM_STEP_ID:-step}"
export HOME="\${ENCODER_PROBE_CACHE_ROOT}/home"
export AITER_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/aiter"
export TRITON_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/torchinductor"
export MIOPEN_USER_DB_PATH="\${ENCODER_PROBE_CACHE_ROOT}/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/miopen-custom-cache"
export PYTORCH_KERNEL_CACHE_PATH="\${ENCODER_PROBE_CACHE_ROOT}/pytorch-kernel"
export NUMBA_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/numba"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMBA_DISABLE_JIT=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "\${HOME}" "\${AITER_CACHE_DIR}" "\${TRITON_CACHE_DIR}" "\${TORCHINDUCTOR_CACHE_DIR}" "\${MIOPEN_USER_DB_PATH}" "\${MIOPEN_CUSTOM_CACHE_DIR}" "\${PYTORCH_KERNEL_CACHE_PATH}" "\${NUMBA_CACHE_DIR}" "${OUT_DIR}/logs"
${body}
EOF
}

embed_body() {
  cat <<EOF
echo "=== ${ENCODER} per-layer embed start \$(date -Is) node=\${SLURM_NODELIST:-unknown} ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_controller.log"
for split in vox1o vox2_cohort; do
  echo "=== ${ENCODER} embed \${split} start \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_controller.log"
  set +e
  pids=()
  for shard in \$(seq 0 \$(( ${NUM_SHARDS} - 1 ))); do
    gpu=\$(( shard % 8 ))
    env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=\${gpu} \\
      "${PYTHON_BIN}" -m spkreasoner.encoder_probe.perlayer embed \\
        --encoder "${ENCODER}" \\
        --out-dir "${OUT_DIR}" \\
        --split "\${split}" \\
        --shard-id "\${shard}" \\
        --num-shards "${NUM_SHARDS}" \\
        --device cuda:0 \\
        --batch-size "${EMBED_BATCH_SIZE}" \\
        --cohort-utterances-per-speaker 10 \\
        --expected-layers "${EXPECTED_LAYERS}" \\
        --log-every 100 \\
        > "${OUT_DIR}/logs/${ENCODER}_embed_\${split}_shard\${shard}.log" 2>&1 &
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
    echo "=== ${ENCODER} embed \${split} failed rc=\${rc} \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_controller.log" >&2
    exit "\${rc}"
  fi
  echo "=== ${ENCODER} embed \${split} done \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_controller.log"
done
env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=0 \\
  "${PYTHON_BIN}" -m spkreasoner.encoder_probe.perlayer score \\
    --encoder "${ENCODER}" \\
    --out-dir "${OUT_DIR}" \\
    --top-n "${TOP_N}" \\
    --expected-layers "${EXPECTED_LAYERS}" \\
    > "${OUT_DIR}/logs/${ENCODER}_score.log" 2>&1
echo "=== ${ENCODER} per-layer score done \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_controller.log"
EOF
}

run_container "$(embed_body)"
