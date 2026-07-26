#!/bin/bash
#
# Large-batch LR short-check: mimo_audio, batch 256/GPU (global 2048), ~400 steps,
# margin 0 / scale 16 diagnostic head. Submit twice with LR=5e-4 and LR=1e-3:
#   LR=5e-4 sbatch slurm/e5_batchlr_check.sbatch
#   LR=1e-3 sbatch slurm/e5_batchlr_check.sbatch

#SBATCH -J spkr-e5-batchlr
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi250:8
#SBATCH --time=04:00:00
#SBATCH --output=logs/encoder_probe_retrain/out_%x_%j.txt
#SBATCH --error=logs/encoder_probe_retrain/err_%x_%j.txt

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
LR="${LR:?Set LR, e.g. LR=5e-4 or LR=1e-3}"
OUT_DIR="${REPO_ROOT}/outputs/encoder_probe_batchlr/mimo_bs256_lr${LR}"

mkdir -p "${REPO_ROOT}/logs/encoder_probe_retrain" "${OUT_DIR}/logs"

bash "${REPO_ROOT}/scripts/encoder_probe_retrain_node.sh" \
  --mode train \
  --encoder mimo_audio \
  --out-dir "${OUT_DIR}" \
  --batch-size 256 \
  --speakers-per-batch 64 \
  --utterances-per-speaker 4 \
  --epochs 1 \
  --epoch-iter-override 400 \
  --optimizer adamw \
  --learning-rate "${LR}" \
  --final-lr "${LR}" \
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
  --log-every 10 \
  --save-every 0
