#!/bin/bash
# E4 Qwen3-Omni full Vox1-O dissociation generation.
#
#   sbatch slurm/e4_qwen3omni_64shard.sbatch
#   SMOKE=1 sbatch --array=0-0 slurm/e4_qwen3omni_64shard.sbatch
#
# Writes outputs/system2/dissociation_full/llm_shards/dissociation.raw.shardXX.jsonl.

#SBATCH -J spkr-e4-omni
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=48:00:00
#SBATCH --output=logs/e4_omni/out_%x_%A_%a.txt
#SBATCH --error=logs/e4_omni/err_%x_%A_%a.txt
#SBATCH --array=0-63

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
VOXPROFILE_ROOT="${VOXPROFILE_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile}"
NUM_TASKS="${NUM_TASKS:-64}"
TASK_ID="${TASK_ID:-${SLURM_ARRAY_TASK_ID}}"
OUT_DIR="${OUT_DIR:-outputs/system2/dissociation_full}"
MODEL_PATH="${MODEL_PATH:-${VOXPROFILE_ROOT}/models/hf/Qwen/Qwen3-Omni-30B-A3B-Instruct}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0.0}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
SMOKE="${SMOKE:-0}"

module purge
module load LUMI
module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827
SIF="${SIF:?Set SIF to the LUMI PyTorch Singularity image.}"

cd "${REPO_ROOT}"
mkdir -p logs/e4_omni "${OUT_DIR}/llm_shards"

JOB_LOCAL_ROOT="${SLURM_TMPDIR:-/tmp}/spkr_e4_omni_${SLURM_JOB_ID}_${TASK_ID}"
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
export HF_HOME="${VOXPROFILE_ROOT}/.cache/hf"
export VLLM_USE_TRITON_FLASH_ATTN=0
export USE_FLASH_ATTENTION=0
export NUMBA_DISABLE_JIT=1
export NUMBA_CACHE_DIR="${JOB_LOCAL_ROOT}/numba_cache"

if [[ "${TASK_ID}" -lt 0 || "${TASK_ID}" -ge "${NUM_TASKS}" ]]; then
  echo "TASK_ID=${TASK_ID} must satisfy 0 <= TASK_ID < NUM_TASKS=${NUM_TASKS}" >&2
  exit 2
fi

echo "E4 Omni shard ${TASK_ID}/${NUM_TASKS} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} SIF=${SIF##*/}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "SMOKE=${SMOKE}"

EXTRA_ARGS=()
if [[ "${SMOKE}" == "1" ]]; then
  EXTRA_ARGS+=(--smoke --limit 1 --stop-on-row-error --force)
fi

singularity exec --home "${HOME}" "${SIF}" env \
  PYTHONPATH="${VOXPROFILE_ROOT}/.deps/lalm_eval:${VOXPROFILE_ROOT}/src:${REPO_ROOT}/src:${REPO_ROOT}/.deps/asr:${PYTHONPATH:-}" \
  NUMBA_DISABLE_JIT=1 \
  NUMBA_CACHE_DIR="${JOB_LOCAL_ROOT}/numba_cache" \
  python -u scripts/e4_qwen3omni_shard.py \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --out-dir "${OUT_DIR}" \
    --model-path "${MODEL_PATH}" \
    --device-map "${DEVICE_MAP}" \
    --torch-dtype "${TORCH_DTYPE}" \
    --attn-implementation "${ATTN_IMPLEMENTATION}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --temperature "${TEMPERATURE}" \
    "${EXTRA_ARGS[@]}"

echo "E4 Omni shard ${TASK_ID} done."
