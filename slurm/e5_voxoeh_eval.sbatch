#!/bin/bash
#
# E5 encoder-probe VoxCeleb1 O/E/H eval only:
# reuse final margin-0 heads, reuse vox1-O and vox2 cohort embeddings,
# embed only E/H minus O, then AS-Norm score O/E/H.
#
#   for e in qwen3_omni kimi_audio salmonn audio_flamingo_3 mimo_audio qwen2_audio; do
#     ENCODER=$e sbatch slurm/e5_voxoeh_eval.sbatch
#   done

#SBATCH -J spkr-e5-oeh
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi250:8
#SBATCH --time=12:00:00
#SBATCH --output=logs/encoder_probe_oeh/out_%x_%j.txt
#SBATCH --error=logs/encoder_probe_oeh/err_%x_%j.txt

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
ENCODER="${ENCODER:?Set ENCODER (qwen3_omni|kimi_audio|salmonn|audio_flamingo_3|mimo_audio|qwen2_audio)}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/encoder_probe_oeh}"
SOURCE_DIR="${SOURCE_DIR:-${REPO_ROOT}/outputs/encoder_probe_final/${ENCODER}}"
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-8}"
LOG_EVERY="${LOG_EVERY:-250}"
STAGGER_SECONDS="${STAGGER_SECONDS:-0}"
DEBUG_EVENTS="${DEBUG_EVENTS:-0}"

mkdir -p "${REPO_ROOT}/logs/encoder_probe_oeh" "${OUT_DIR}/logs"
echo "E5 O/E/H eval ${ENCODER} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} out=${OUT_DIR}" \
  | tee -a "${OUT_DIR}/logs/${ENCODER}_oeh_controller.log"

debug_args=()
if [[ "${DEBUG_EVENTS}" == "1" ]]; then
  debug_args=(--debug-events)
fi

bash "${REPO_ROOT}/scripts/encoder_probe_oeh_node.sh" \
  --encoder "${ENCODER}" \
  --out-dir "${OUT_DIR}" \
  --source-dir "${SOURCE_DIR}" \
  --embed-batch-size "${EMBED_BATCH_SIZE}" \
  --log-every "${LOG_EVERY}" \
  --stagger-seconds "${STAGGER_SECONDS}" \
  "${debug_args[@]}"

echo "E5 O/E/H eval ${ENCODER} done $(date -Is)" | tee -a "${OUT_DIR}/logs/${ENCODER}_oeh_controller.log"
