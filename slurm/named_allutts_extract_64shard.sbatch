#!/bin/bash
# W2V-BERT all-utts NAMED cohort extraction.
# Builds per-utterance T1/T2 named features for all VoxCeleb2-dev utterances of
# the all-utts embedding cohort speakers. Scope: named cohort only.
#
#   sbatch slurm/named_allutts_extract_64shard.sbatch
#
#SBATCH -J spkr-named-allutts
#SBATCH -p small-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=logs/named_allutts/out_%x_%A_%a.txt
#SBATCH --error=logs/named_allutts/err_%x_%A_%a.txt
#SBATCH --array=0-63

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
NUM_TASKS="${NUM_TASKS:-64}"
TASK_ID="${TASK_ID:-${SLURM_ARRAY_TASK_ID}}"

module purge
module load LUMI
module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827

cd "${REPO_ROOT}"
mkdir -p logs/named_allutts

export PYTHONPATH="${REPO_ROOT}/.deps/asr:${REPO_ROOT}/src"

JOB_LOCAL_ROOT="${SLURM_TMPDIR:-/tmp}/spkr_named_allutts_${SLURM_JOB_ID}_${TASK_ID}"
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
export VOXPROFILE_CREPE_BACKEND="${VOXPROFILE_CREPE_BACKEND:-lite}"
export VOXPROFILE_CREPE_LITE_BATCH_FRAMES="${VOXPROFILE_CREPE_LITE_BATCH_FRAMES:-256}"
export VOXPROFILE_RMVPE_BACKEND="${VOXPROFILE_RMVPE_BACKEND:-local}"
export VOXPROFILE_CREPE_DEVICE="${VOXPROFILE_CREPE_DEVICE:-cuda:0}"
export VOXPROFILE_RMVPE_DEVICE="${VOXPROFILE_RMVPE_DEVICE:-cuda:0}"
export VOXPROFILE_F0_TOOL_TIMEOUT_SEC="${VOXPROFILE_F0_TOOL_TIMEOUT_SEC:-240}"

if [[ "${TASK_ID}" -lt 0 || "${TASK_ID}" -ge "${NUM_TASKS}" ]]; then
  echo "TASK_ID=${TASK_ID} must satisfy 0 <= TASK_ID < NUM_TASKS=${NUM_TASKS}" >&2
  exit 2
fi

ulimit -v unlimited || true
echo "named allutts shard ${TASK_ID}/${NUM_TASKS} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} SIF=${SIF##*/}"
echo "virtual memory limit: $(ulimit -v)"

singularity exec --home "${HOME}" "${SIF}" \
  python3 scripts/named_allutts_extract_shard.py --task-id "${TASK_ID}" --num-tasks "${NUM_TASKS}"

echo "named allutts shard ${TASK_ID} done."
