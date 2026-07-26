#!/bin/bash
#
# E5 SECOND PASS — standard AAM recipe: scale 32, margin 0 -> 0.2 (exp ramp epoch 2 -> fix at
# epoch 5; MarginScheduler defaults), AdamW 1e-3 const, 10 epochs, num_avg 3. Upper-bound table
# complementing the margin-0/s16 linear-probe table in outputs/encoder_probe_final/.
#
#   ENCODER=mimo_audio sbatch slurm/e5_margin_retrain.sbatch   # validator first
#   then the rest after the validator's margin ramp looks healthy.

#SBATCH -J spkr-e5-margin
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
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/encoder_probe_margin/${ENCODER}}"

# run-proven batch tiers ONLY (see e5_final_retrain.sbatch OOM history)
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
echo "E5 margin-recipe ${ENCODER} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} batch=${BATCH_SIZE}x8" \
  | tee -a "${OUT_DIR}/logs/${ENCODER}_margin_controller.log"

bash "${REPO_ROOT}/scripts/encoder_probe_retrain_node.sh" \
  --mode full \
  --encoder "${ENCODER}" \
  --out-dir "${OUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --speakers-per-batch "${SPEAKERS_PER_BATCH}" \
  --utterances-per-speaker 4 \
  --epochs 10 \
  --optimizer adamw \
  --learning-rate 1e-3 \
  --final-lr 1e-3 \
  --weight-decay 1e-4 \
  --warm-up-epoch 1 \
  --scale-ratio 1 \
  --aam-margin 0.2 \
  --initial-margin 0.0 \
  --aam-scale 32 \
  --num-avg 3 \
  --num-workers 6 \
  --prefetch-factor 4 \
  --aug-prob 0.6 \
  --save-every 500

echo "E5 margin-recipe ${ENCODER} done $(date -Is)" | tee -a "${OUT_DIR}/logs/${ENCODER}_margin_controller.log"
