#!/bin/bash
#
# E5 decisive run: mimo_audio (codec encoder = positive-control backbone) full 5994-way head
# training on the multi-worker DataLoader pipeline (~2.5 s/step), multi-epoch, margin OFF,
# then embed + AS-Norm score => does the mimo encoder carry recoverable speaker identity?
#
#   sbatch slurm/e5_mimo_fullfast.sbatch

#SBATCH -J spkr-e5-mimo-fullfast
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi250:8
#SBATCH --time=36:00:00
#SBATCH --output=logs/encoder_probe_retrain/out_%x_%j.txt
#SBATCH --error=logs/encoder_probe_retrain/err_%x_%j.txt

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/encoder_probe_mimo_check/mimo_fullfast}"

mkdir -p "${REPO_ROOT}/logs/encoder_probe_retrain" "${OUT_DIR}/logs"

bash "${REPO_ROOT}/scripts/encoder_probe_retrain_node.sh" \
  --mode full \
  --encoder mimo_audio \
  --out-dir "${OUT_DIR}" \
  --batch-size 64 \
  --speakers-per-batch 16 \
  --utterances-per-speaker 4 \
  --epochs 6 \
  --optimizer adamw \
  --learning-rate 5e-4 \
  --final-lr 5e-4 \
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
