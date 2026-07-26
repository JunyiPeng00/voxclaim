#!/bin/bash
#
# Full E5 encoder-probe retrain: frozen encoder + WeSpeaker MHFA/arcmargin SV head.
#
# Example:
#   ENCODER=qwen3_omni sbatch slurm/encoder_probe_retrain.sbatch
#   ENCODER=qwen2_audio BATCH_SIZE=64 SPEAKERS_PER_BATCH=16 sbatch slurm/encoder_probe_retrain.sbatch
#   ENCODER=salmonn LEARNING_RATE=0.05 WARM_UP_EPOCH=1 sbatch slurm/encoder_probe_retrain.sbatch

#SBATCH -J spkr-e5-retrain
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi250:8
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/encoder_probe_retrain/out_%x_%j.txt
#SBATCH --error=logs/encoder_probe_retrain/err_%x_%j.txt

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
singularity shell "$SIF" <<'EOF'
exit
EOF

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/encoder_probe_retrain}"
ENCODER="${ENCODER:?Set ENCODER to qwen3_omni, qwen2_audio, audio_flamingo_3, kimi_audio, mimo_audio, or salmonn}"
UTTERANCES_PER_SPEAKER="${UTTERANCES_PER_SPEAKER:-4}"
MASTER_PORT="${MASTER_PORT:-29670}"
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-8}"
EPOCHS="${EPOCHS:-15}"
LEARNING_RATE="${LEARNING_RATE:-0.1}"
WARM_UP_EPOCH="${WARM_UP_EPOCH:-3}"

mkdir -p "${REPO_ROOT}/logs/encoder_probe_retrain" "${OUT_DIR}/logs"

case "${ENCODER}" in
  qwen3_omni)
    BATCH_SIZE="${BATCH_SIZE:-96}"
    SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-24}"
    ;;
  salmonn)
    BATCH_SIZE="${BATCH_SIZE:-40}"
    SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-10}"
    ;;
  qwen2_audio|audio_flamingo_3|kimi_audio|mimo_audio)
    BATCH_SIZE="${BATCH_SIZE:-64}"
    SPEAKERS_PER_BATCH="${SPEAKERS_PER_BATCH:-16}"
    ;;
  *)
    echo "Unsupported ENCODER=${ENCODER}" >&2
    exit 2
    ;;
esac

on_requeue_signal() {
  echo "Received USR1 at $(date -Is); requeueing ${SLURM_JOB_ID}" | tee -a "${OUT_DIR}/logs/${ENCODER}_full_controller.log"
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
}
trap on_requeue_signal USR1

echo "E5 retrain ${ENCODER} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} local_batch=${BATCH_SIZE} global_batch=$((BATCH_SIZE * 8))" | tee -a "${OUT_DIR}/logs/${ENCODER}_full_controller.log"

bash "${REPO_ROOT}/scripts/encoder_probe_retrain_node.sh" \
  --mode full \
  --encoder "${ENCODER}" \
  --out-dir "${OUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --speakers-per-batch "${SPEAKERS_PER_BATCH}" \
  --utterances-per-speaker "${UTTERANCES_PER_SPEAKER}" \
  --epochs "${EPOCHS}" \
  --learning-rate "${LEARNING_RATE}" \
  --warm-up-epoch "${WARM_UP_EPOCH}" \
  --master-port "${MASTER_PORT}" \
  --embed-batch-size "${EMBED_BATCH_SIZE}"

echo "E5 retrain ${ENCODER} done at $(date -Is)" | tee -a "${OUT_DIR}/logs/${ENCODER}_full_controller.log"
