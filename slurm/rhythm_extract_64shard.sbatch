#!/bin/bash
# Rhythm/disfluency probe extraction — 64-shard SLURM array (A.5c Phase 1).
# Each array task transcribes+aligns (Qwen3-ASR / Whisper fallback) + parselmouth-acoustic
# over its shard of the unique utt list, writing rhythm.shard{TASK_ID}.jsonl.
# Modeled on voxprofile/slurm/04_technical_report_qwen3_32b.sbatch (array + job-local caches),
# but in-process model load (no vLLM server) since the ASR model is small.
#
#   sbatch slurm/rhythm_extract_64shard.sbatch
#
#SBATCH -J spkr-rhythm
#SBATCH -p small-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=logs/rhythm/out_%x_%A_%a.txt
#SBATCH --error=logs/rhythm/err_%x_%A_%a.txt
#SBATCH --array=0-63

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
NUM_TASKS="${NUM_TASKS:-64}"
TASK_ID="${TASK_ID:-${SLURM_ARRAY_TASK_ID}}"

module purge
module load LUMI
module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827   # standardized 2.7.1

cd "${REPO_ROOT}"
mkdir -p logs/rhythm

# Clean 2.7.1 overlay (qwen_asr + parselmouth + loralib); NOT .deps/reasoner (numpy conflict).
export PYTHONPATH="${REPO_ROOT}/.deps/asr:${REPO_ROOT}/src"

# Per-array-task local caches to avoid aiter/triton/MIOpen JIT lock contention on LUMI.
JOB_LOCAL_ROOT="${SLURM_TMPDIR:-/tmp}/spkr_rhythm_${SLURM_JOB_ID}_${TASK_ID}"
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
# ROCm: prefer eager attention; do not require flash-attn for the forced aligner.
export VLLM_USE_TRITON_FLASH_ATTN=0
export USE_FLASH_ATTENTION=0

if [[ "${TASK_ID}" -lt 0 || "${TASK_ID}" -ge "${NUM_TASKS}" ]]; then
  echo "TASK_ID=${TASK_ID} must satisfy 0 <= TASK_ID < NUM_TASKS=${NUM_TASKS}" >&2
  exit 2
fi

echo "rhythm shard ${TASK_ID}/${NUM_TASKS}  job=${SLURM_JOB_ID}  node=${SLURM_NODELIST}  SIF=${SIF##*/}"

# rhythm_extract_shard.py: built by the A.5c executor. Must accept --task-id/--num-tasks,
# read the deduped utt list, select shard (idx % NUM_TASKS == TASK_ID), run ASR(word/char ts)
# + parselmouth, and write outputs/verbalizability_vox1o_rhythm/cache/rhythm.shard${TASK_ID}.jsonl.
singularity exec --home "${HOME}" "${SIF}" \
  python3 scripts/rhythm_extract_shard.py --task-id "${TASK_ID}" --num-tasks "${NUM_TASKS}"

echo "rhythm shard ${TASK_ID} done."
