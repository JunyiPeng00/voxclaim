#!/bin/bash
#
# E5 head-free per-layer encoder probe: frozen encoder frame means + AS-Norm.
#
# Example:
#   ENCODER=qwen3_omni sbatch slurm/encoder_probe_perlayer.sbatch

#SBATCH -J spkr-e5-perlayer
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi250:8
#SBATCH --time=08:00:00
#SBATCH --output=logs/encoder_probe_perlayer/out_%x_%j.txt
#SBATCH --error=logs/encoder_probe_perlayer/err_%x_%j.txt

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
singularity shell $SIF <<'EOF'
exit
EOF

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/encoder_probe_perlayer}"
ENCODER="${ENCODER:?Set ENCODER to qwen3_omni, qwen2_audio, audio_flamingo_3, or salmonn}"
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-}"
TOP_N="${TOP_N:-300}"

mkdir -p "${REPO_ROOT}/logs/encoder_probe_perlayer" "${OUT_DIR}/logs"

echo "E5 per-layer ${ENCODER} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} out=${OUT_DIR}" | tee -a "${OUT_DIR}/logs/${ENCODER}_controller.log"

args=(--encoder "${ENCODER}" --out-dir "${OUT_DIR}" --top-n "${TOP_N}")
if [[ -n "${EMBED_BATCH_SIZE}" ]]; then
  args+=(--embed-batch-size "${EMBED_BATCH_SIZE}")
fi

bash "${REPO_ROOT}/scripts/encoder_probe_perlayer_node.sh" "${args[@]}"

echo "E5 per-layer ${ENCODER} done at $(date -Is)" | tee -a "${OUT_DIR}/logs/${ENCODER}_controller.log"
