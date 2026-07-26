#!/bin/bash
#
# E5 FINAL 6-encoder probe retrain (identical recipe across encoders => comparable table):
# frozen encoder + MHFA + subcenter-cosine head (margin 0, scale 16), AdamW 1e-3 const
# (validated at global 2048 on mimo), 6 epochs, multi-worker DataLoader, then embed + AS-Norm EER.
#
#   for e in qwen2_audio audio_flamingo_3 kimi_audio mimo_audio qwen3_omni salmonn; do
#     ENCODER=$e sbatch slurm/e5_final_retrain.sbatch
#   done

#SBATCH -J spkr-e5-final
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi250:8
#SBATCH --time=46:00:00
#SBATCH --output=logs/encoder_probe_retrain/out_%x_%j.txt
#SBATCH --error=logs/encoder_probe_retrain/err_%x_%j.txt

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
ENCODER="${ENCODER:?Set ENCODER (qwen2_audio|audio_flamingo_3|kimi_audio|mimo_audio|qwen3_omni|salmonn)}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/encoder_probe_final/${ENCODER}}"

# batch tiers (batch = spb x 4); override via BATCH_SIZE/SPEAKERS_PER_BATCH env.
# OOM history 2026-06-11: qwen2/AF3 OOM at 256 AND 128 (all-layer hidden stack);
# salmonn OOM at 160 (37.8GB collate tensor). Use the batches PROVEN in real runs:
# qwen3 128 (completed, EER 1.11), kimi/mimo 256 (running), qwen2/AF3 64, salmonn 40.
if [[ -z "${BATCH_SIZE:-}" ]]; then
  case "${ENCODER}" in
    qwen3_omni)                  BATCH_SIZE=128; SPEAKERS_PER_BATCH=32 ;;
    qwen2_audio|audio_flamingo_3) BATCH_SIZE=64; SPEAKERS_PER_BATCH=16 ;;
    salmonn)                      BATCH_SIZE=40; SPEAKERS_PER_BATCH=10 ;;
    *)                           BATCH_SIZE=256; SPEAKERS_PER_BATCH=64 ;;
  esac
fi
SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-$((BATCH_SIZE / 4))}"

mkdir -p "${REPO_ROOT}/logs/encoder_probe_retrain" "${OUT_DIR}/logs"
echo "E5 final ${ENCODER} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} batch=${BATCH_SIZE}x8" \
  | tee -a "${OUT_DIR}/logs/${ENCODER}_final_controller.log"

bash "${REPO_ROOT}/scripts/encoder_probe_retrain_node.sh" \
  --mode full \
  --encoder "${ENCODER}" \
  --out-dir "${OUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --speakers-per-batch "${SPEAKERS_PER_BATCH}" \
  --utterances-per-speaker 4 \
  --epochs 6 \
  --optimizer adamw \
  --learning-rate 1e-3 \
  --final-lr 1e-3 \
  --weight-decay 1e-4 \
  --warm-up-epoch 1 \
  --scale-ratio 1 \
  --aam-margin 0 \
  --initial-margin 0 \
  --aam-scale 16 \
  --num-avg 1 \
  --num-workers 6 \
  --prefetch-factor 4 \
  --aug-prob 0.6 \
  --save-every 500

echo "E5 final ${ENCODER} done $(date -Is)" | tee -a "${OUT_DIR}/logs/${ENCODER}_final_controller.log"
