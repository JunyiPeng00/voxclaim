#!/bin/bash
# Build the W2V-BERT all-utts NAMED cohort manifest from VoxCeleb2-dev LMDB keys.

#SBATCH -J spkr-named-manifest
#SBATCH -p small-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=logs/named_allutts/out_%x_%j.txt
#SBATCH --error=logs/named_allutts/err_%x_%j.txt

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
NUM_TASKS="${NUM_TASKS:-64}"

module purge
module load LUMI
module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827

cd "${REPO_ROOT}"
mkdir -p logs/named_allutts

export PYTHONPATH="${REPO_ROOT}/.deps/asr:${REPO_ROOT}/src"

JOB_LOCAL_ROOT="${SLURM_TMPDIR:-/tmp}/spkr_named_manifest_${SLURM_JOB_ID}"
mkdir -p \
  "${JOB_LOCAL_ROOT}/home" \
  "${JOB_LOCAL_ROOT}/triton" \
  "${JOB_LOCAL_ROOT}/torchinductor" \
  "${JOB_LOCAL_ROOT}/miopen" \
  "${JOB_LOCAL_ROOT}/xdg_cache"
export HOME="${JOB_LOCAL_ROOT}/home"
export TRITON_CACHE_DIR="${JOB_LOCAL_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_LOCAL_ROOT}/torchinductor"
export MIOPEN_USER_DB_PATH="${JOB_LOCAL_ROOT}/miopen"
export MIOPEN_CUSTOM_CACHE_DIR="${JOB_LOCAL_ROOT}/miopen"
export XDG_CACHE_HOME="${JOB_LOCAL_ROOT}/xdg_cache"

ulimit -v unlimited || true
echo "named allutts manifest job=${SLURM_JOB_ID} node=${SLURM_NODELIST} SIF=${SIF##*/}"
echo "virtual memory limit: $(ulimit -v)"

singularity exec --home "${HOME}" "${SIF}" \
  python3 scripts/named_allutts_build_manifest.py --num-tasks "${NUM_TASKS}"

echo "named allutts manifest done."
