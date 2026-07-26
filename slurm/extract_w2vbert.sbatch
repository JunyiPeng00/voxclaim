#!/bin/bash
#
# W2V-BERT SV extraction for the verbalizability robustness column.
# One array task extracts one pre-split shard for each set.
#
#   sbatch slurm/extract_w2vbert.sbatch
#
#SBATCH -J spkr-w2vbert
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=320G
#SBATCH --time=04:00:00
#SBATCH --output=logs/w2vbert/out_%x_%A_%a.txt
#SBATCH --error=logs/w2vbert/err_%x_%A_%a.txt
#SBATCH --array=0-15

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
RECIPE_ROOT="${RECIPE_ROOT:-/scratch/project_465002055/junyi/sv/wespeaker_dev/wespeaker_hubert}"
OUT_ROOT="${REPO_ROOT}/outputs/verbalizability_w2vbert"
CONFIG_PATH="${OUT_ROOT}/config_w2vbert_local.yaml"
MODEL_PATH="${REPO_ROOT}/third_party/w2vbert_sv/mhfa_W2VB_ft_v5/models/avg_model.pt"
NUM_TASKS="${NUM_TASKS:-16}"
TASK_ID="${TASK_ID:-${SLURM_ARRAY_TASK_ID}}"
NUM_WORKERS="${NUM_WORKERS:-3}"
PYTORCH_MODULE="${PYTORCH_MODULE:-PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404}"

module purge
module load LUMI
module load "${PYTORCH_MODULE}"

cd "${REPO_ROOT}"
mkdir -p logs/w2vbert

if [[ "${TASK_ID}" -lt 0 || "${TASK_ID}" -ge "${NUM_TASKS}" ]]; then
  echo "TASK_ID=${TASK_ID} must satisfy 0 <= TASK_ID < NUM_TASKS=${NUM_TASKS}" >&2
  exit 2
fi

JOB_LOCAL_ROOT="${SLURM_TMPDIR:-/tmp}/spkr_w2vbert_${SLURM_JOB_ID}_${TASK_ID}"
mkdir -p \
  "${JOB_LOCAL_ROOT}/home/.cache" \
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
export HF_HOME="${REPO_ROOT}/.cache/hf"

echo "w2vbert shard ${TASK_ID}/${NUM_TASKS} job=${SLURM_JOB_ID} node=${SLURM_NODELIST} SIF=${SIF##*/}"

run_set() {
  local set_name="$1"
  local lmdb_path="$2"
  local batch_size="$3"
  local split_file="${OUT_ROOT}/emb/${set_name}/log/split_$(printf "%03d" "${TASK_ID}")"
  local embed_dir="${OUT_ROOT}/emb/${set_name}"
  local embed_ark="${embed_dir}/xvector_$(printf "%03d" "${TASK_ID}").ark"
  local log_file="${embed_dir}/log/split_$(printf "%03d" "${TASK_ID}").log"

  mkdir -p "${embed_dir}/log"
  if [[ ! -f "${split_file}" ]]; then
    echo "Missing split file: ${split_file}" >&2
    exit 2
  fi
  rm -f "${embed_ark}" "${embed_ark%.ark}.scp"

  singularity exec --home "${HOME}" "${SIF}" bash -lc "
    set -euo pipefail
    cd '${RECIPE_ROOT}'
    export WESPEAKER_RECIPE_ROOT='${RECIPE_ROOT}'
    export PYTHONPATH='${REPO_ROOT}/third_party/w2vbert_sv/python_shims:${RECIPE_ROOT}':\${PYTHONPATH:-}
    CUDA_VISIBLE_DEVICES=0 python -u wespeaker/bin/extract.py \
      --config '${CONFIG_PATH}' \
      --model_path '${MODEL_PATH}' \
      --data_type raw \
      --data_list '${split_file}' \
      --embed_ark '${embed_ark}' \
      --gpu-id 0 \
      --batch-size '${batch_size}' \
      --num-workers '${NUM_WORKERS}' \
      --train_lmdb '${lmdb_path}' \
      --aug-prob 0.0 \
      > '${log_file}' 2>&1
  "

  local n
  n="$(wc -l < "${embed_ark%.ark}.scp")"
  echo "${set_name} shard ${TASK_ID}: ${n} embeddings"
}

run_set "vox1_O_test" "/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vox1.lmdb" 1
run_set "vox2_cohort" "/scratch/project_465002055/junyi/data/lmdb/wespeaker_vox2_dev.lmdb" 4
run_set "vox1_fit" "/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vox1.lmdb" 4

echo "w2vbert shard ${TASK_ID} done."
