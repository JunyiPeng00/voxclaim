#!/bin/bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner}"
JOBID="${1:-19069995}"
RECIPE_ROOT="${RECIPE_ROOT:-/scratch/project_465002055/junyi/sv/wespeaker_dev/wespeaker_hubert}"
OUT_ROOT="${REPO_ROOT}/outputs/verbalizability_w2vbert"
CONFIG_PATH="${OUT_ROOT}/config_w2vbert_local.yaml"
MODEL_PATH="${REPO_ROOT}/third_party/w2vbert_sv/mhfa_W2VB_ft_v5/models/avg_model.pt"
MINI_LIST="${OUT_ROOT}/data/_mini/raw.list"
VOX1_LMDB="/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vox1.lmdb"
PYTORCH_MODULE="${PYTORCH_MODULE:-PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404}"

module purge
module load LUMI
module load "${PYTORCH_MODULE}"

cd "${REPO_ROOT}"
mkdir -p "${OUT_ROOT}/phase_a" logs/w2vbert

WAVS_NUM="$(wc -l < "${MINI_LIST}")"

srun --jobid="${JOBID}" --overlap \
  --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=7 \
  bash -lc '
    set -euo pipefail
    JOB_LOCAL_ROOT="${SLURM_TMPDIR:-/tmp}/spkr_w2vbert_phase_a_${SLURM_JOB_ID:-nojob}"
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
    export HF_HOME="'"${REPO_ROOT}"'/.cache/hf"
    singularity exec --home "${HOME}" "'"${SIF}"'" bash -lc '"'"'
      set -euo pipefail
      cd "'"${RECIPE_ROOT}"'"
      export WESPEAKER_RECIPE_ROOT="'"${RECIPE_ROOT}"'"
      export PYTHONPATH="'"${REPO_ROOT}"'/third_party/w2vbert_sv/python_shims:'"${RECIPE_ROOT}"':${PYTHONPATH:-}"
      bash tools/extract_embedding.sh \
        --exp_dir "'"${OUT_ROOT}"'/phase_a" \
        --config_path "'"${CONFIG_PATH}"'" \
        --model_path "'"${MODEL_PATH}"'" \
        --data_type raw \
        --data_list "'"${MINI_LIST}"'" \
        --data_lmdb "'"${VOX1_LMDB}"'" \
        --wavs_num "'"${WAVS_NUM}"'" \
        --store_dir mini \
        --batch_size 1 \
        --num_workers 3 \
        --nj 1 \
        --exp_subdir emb \
        --gpus "[0]" \
        2>&1 | tee "'"${OUT_ROOT}"'/phase_a/extract_mini.log"
    '"'"'
  '

cd "${REPO_ROOT}"
python scripts/w2vbert_robustness.py check-mini
