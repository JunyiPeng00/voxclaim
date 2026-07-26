#!/bin/bash
# E4 dissociation final merge and metrics.
#
#   sbatch --dependency=afterok:<ASR_JOB>:<OMNI_JOB> slurm/e4_finalize.sbatch

#SBATCH -J spkr-e4-final
#SBATCH -p small
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/e4_finalize/out_%x_%j.txt
#SBATCH --error=logs/e4_finalize/err_%x_%j.txt

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
OUT_DIR="${OUT_DIR:-outputs/system2/dissociation_full}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"

module purge
module load LUMI
module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827
SIF="${SIF:?Set SIF to the LUMI PyTorch Singularity image.}"

cd "${REPO_ROOT}"
mkdir -p logs/e4_finalize "${OUT_DIR}"

ARGS=()
if [[ "${ALLOW_PARTIAL}" == "1" ]]; then
  ARGS+=(--allow-partial)
fi

singularity exec "${SIF}" env \
  PYTHONPATH="${REPO_ROOT}/.deps/asr:${REPO_ROOT}/src:${PYTHONPATH:-}" \
  python -u scripts/e4_dissociation_finalize.py \
    --out-dir "${OUT_DIR}" \
    "${ARGS[@]}"

echo "E4 finalize done."
