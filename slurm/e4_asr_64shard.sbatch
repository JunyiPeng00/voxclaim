#!/bin/bash
# E4 Qwen3-ASR transcript cache for the full Vox1-O cleaned trial list.
#
#   sbatch slurm/e4_asr_64shard.sbatch
#
# Writes outputs/system2/dissociation_full/asr_shards/asr.shardXX.jsonl.

#SBATCH -J spkr-e4-asr
#SBATCH -p small-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=logs/e4_asr/out_%x_%A_%a.txt
#SBATCH --error=logs/e4_asr/err_%x_%A_%a.txt
#SBATCH --array=0-63

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
NUM_TASKS="${NUM_TASKS:-64}"
TASK_ID="${TASK_ID:-${SLURM_ARRAY_TASK_ID}}"
OUT_DIR="${OUT_DIR:-outputs/system2/dissociation_full}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ENGINE="${ENGINE:-qwen3}"
LIMIT="${LIMIT:-}"

module purge
module load LUMI
module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827
SIF="${SIF:?Set SIF to the LUMI PyTorch Singularity image.}"

cd "${REPO_ROOT}"
mkdir -p logs/e4_asr "${OUT_DIR}/asr_shards"

JOB_LOCAL_ROOT="${SLURM_TMPDIR:-/tmp}/spkr_e4_asr_${SLURM_JOB_ID}_${TASK_ID}"
mkdir -p \
  "${JOB_LOCAL_ROOT}/home/.aiter/jit/build" \
  "${JOB_LOCAL_ROOT}/aiter/jit/build" \
  "${JOB_LOCAL_ROOT}/triton" \
  "${JOB_LOCAL_ROOT}/torchinductor" \
  "${JOB_LOCAL_ROOT}/miopen" \
  "${JOB_LOCAL_ROOT}/xdg_cache"
export HOME="${JOB_LOCAL_ROOT}/home"
export AITER_CACHE_DIR="${JOB_LOCAL_ROOT}/aiter"
export TRITON_CACHE_DIR="${JOB_LOCAL_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_LOCAL_ROOT}/torchinductor"
export MIOPEN_USER_DB_PATH="${JOB_LOCAL_ROOT}/miopen"
export MIOPEN_CUSTOM_CACHE_DIR="${JOB_LOCAL_ROOT}/miopen"
export XDG_CACHE_HOME="${JOB_LOCAL_ROOT}/xdg_cache"
export HF_HOME="${REPO_ROOT}/.cache/hf"
export VLLM_USE_TRITON_FLASH_ATTN=0
export USE_FLASH_ATTENTION=0

if [[ "${TASK_ID}" -lt 0 || "${TASK_ID}" -ge "${NUM_TASKS}" ]]; then
  echo "TASK_ID=${TASK_ID} must satisfy 0 <= TASK_ID < NUM_TASKS=${NUM_TASKS}" >&2
  exit 2
fi

echo "E4 ASR shard ${TASK_ID}/${NUM_TASKS} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} SIF=${SIF##*/}"

EXTRA_ARGS=()
if [[ -n "${LIMIT}" ]]; then
  EXTRA_ARGS+=(--limit "${LIMIT}" --force)
fi

singularity exec --home "${HOME}" "${SIF}" env \
  PYTHONPATH="${REPO_ROOT}/.deps/asr:${REPO_ROOT}/src:${PYTHONPATH:-}" \
  NUMBA_DISABLE_JIT=1 \
  NUMBA_CACHE_DIR="${JOB_LOCAL_ROOT}/numba_cache" \
  python -u scripts/e4_asr_shard.py \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --out-dir "${OUT_DIR}" \
    --engine "${ENGINE}" \
    --batch-size "${BATCH_SIZE}" \
    "${EXTRA_ARGS[@]}"

echo "E4 ASR shard ${TASK_ID} done."
