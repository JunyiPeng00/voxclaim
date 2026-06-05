#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <jobid> <encoder>" >&2
  exit 2
fi

JOBID=$1
ENCODER=$2
OUT_DIR=${OUT_DIR:-/scratch/project_465002316/junyi/spkreasoner/outputs/encoder_probe}
PROJECT_ROOT=${PROJECT_ROOT:-/scratch/project_465002316/junyi/spkreasoner}
VOXPROFILE_DEPS=${VOXPROFILE_DEPS:-/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval}
MAX_STEPS=${MAX_STEPS:-10000}
PYTHON_BIN=${PYTHON_BIN:-/user-software/venv/pytorch/bin/python}

mkdir -p "${OUT_DIR}/logs"

remote_common_prefix() {
  local cache_suffix=$1
  cat <<REMOTE
module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
taskset -pc 0-64 \$\$ >/dev/null
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src:${VOXPROFILE_DEPS}:\${PYTHONPATH:-}"
export ENCODER_PROBE_CACHE_ROOT="/tmp/encoder_probe_${ENCODER}_${cache_suffix}_\${SLURM_JOB_ID}_\${SLURM_STEP_ID:-step}"
export HOME="\$ENCODER_PROBE_CACHE_ROOT/home"
export AITER_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/aiter"
export TRITON_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/torchinductor"
export MIOPEN_USER_DB_PATH="\$ENCODER_PROBE_CACHE_ROOT/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/miopen-custom-cache"
mkdir -p "\$HOME" "\$AITER_CACHE_DIR" "\$TRITON_CACHE_DIR" "\$TORCHINDUCTOR_CACHE_DIR" "\$MIOPEN_USER_DB_PATH" "\$MIOPEN_CUSTOM_CACHE_DIR"
REMOTE
}

run_worker() {
  local split=$1
  local gpu=$2
  local log_file="${OUT_DIR}/logs/${ENCODER}_${split}_gpu${gpu}.log"
  local remote
  remote="$(remote_common_prefix "${split}_gpu${gpu}")"$'\n'"env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=${gpu} singularity exec \"\$SIF\" ${PYTHON_BIN} -m spkreasoner.encoder_probe.extract --encoder \"${ENCODER}\" --out-dir \"${OUT_DIR}\" --split \"${split}\" --shard-id \"${gpu}\" --num-shards 8 --device cuda:0"
  /usr/bin/srun --export=ALL --overlap --jobid="${JOBID}" -n1 bash -lc "${remote}" > "${log_file}" 2>&1 &
}

wait_all() {
  local status=0
  local pid
  for pid in "$@"; do
    if ! wait "${pid}"; then
      status=1
    fi
  done
  return "${status}"
}

run_split() {
  local split=$1
  local pids=()
  echo "=== ${ENCODER} extract ${split} start $(date -Is) ==="
  for gpu in 0 1 2 3 4 5 6 7; do
    run_worker "${split}" "${gpu}"
    pids+=("$!")
  done
  if ! wait_all "${pids[@]}"; then
    echo "=== ${ENCODER} extract ${split} failed $(date -Is) ===" >&2
    return 1
  fi
  echo "=== ${ENCODER} extract ${split} done $(date -Is) ==="
}

run_train_score() {
  local stage=$1
  shift
  local remote
  remote="$(remote_common_prefix "${stage}")"$'\n'"env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=0 singularity exec \"\$SIF\" ${PYTHON_BIN} -m spkreasoner.encoder_probe.train_score ${stage} --encoder \"${ENCODER}\" --out-dir \"${OUT_DIR}\" $*"
  /usr/bin/srun --export=ALL --overlap --jobid="${JOBID}" -n1 bash -lc "${remote}"
}

run_split vox1o
run_split vox2_cohort
run_split vox2_train

echo "=== ${ENCODER} phase1 start $(date -Is) ==="
run_train_score phase1
echo "=== ${ENCODER} train start $(date -Is) ==="
run_train_score train --max-steps "${MAX_STEPS}"
echo "=== ${ENCODER} score start $(date -Is) ==="
run_train_score score
echo "=== ${ENCODER} all done $(date -Is) ==="
