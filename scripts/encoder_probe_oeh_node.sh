#!/usr/bin/env bash

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  encoder_probe_oeh_node.sh --encoder NAME [options]

Options:
  --out-dir DIR             Default: outputs/encoder_probe_oeh
  --source-dir DIR          Default: outputs/encoder_probe_final/<encoder>
  --embed-batch-size N      Default: 8
  --log-every N             Default: 250
  --stagger-seconds N       Sleep between GPU worker launches. Default: 0
  --debug-events            Print embed stage/flush debug events
EOF
}

ENCODER=""
PROJECT_ROOT="${PROJECT_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
VOXPROFILE_DEPS="${VOXPROFILE_DEPS:-/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/outputs/encoder_probe_oeh}"
SOURCE_DIR=""
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-8}"
LOG_EVERY="${LOG_EVERY:-250}"
STAGGER_SECONDS="${STAGGER_SECONDS:-0}"
DEBUG_EVENTS="${DEBUG_EVENTS:-0}"
PYTHON_BIN="${PYTHON_BIN:-/user-software/venv/pytorch/bin/python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --encoder) ENCODER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --source-dir) SOURCE_DIR="$2"; shift 2 ;;
    --embed-batch-size) EMBED_BATCH_SIZE="$2"; shift 2 ;;
    --log-every) LOG_EVERY="$2"; shift 2 ;;
    --stagger-seconds) STAGGER_SECONDS="$2"; shift 2 ;;
    --debug-events) DEBUG_EVENTS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${ENCODER}" ]]; then
  usage
  exit 2
fi

SOURCE_DIR="${SOURCE_DIR:-${PROJECT_ROOT}/outputs/encoder_probe_final/${ENCODER}}"
mkdir -p "${OUT_DIR}/logs"

run_container() {
  singularity shell $SIF <<EOF
set -euo pipefail
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src:${VOXPROFILE_DEPS}:\${PYTHONPATH:-}"
export ENCODER_PROBE_CACHE_ROOT="\${SLURM_TMPDIR:-/tmp}/encoder_probe_oeh_${ENCODER}_\${SLURM_JOB_ID:-manual}"
export HOME="\${ENCODER_PROBE_CACHE_ROOT}/home"
export AITER_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/aiter"
export TRITON_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/torchinductor"
export MIOPEN_USER_DB_PATH="\${ENCODER_PROBE_CACHE_ROOT}/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="\${ENCODER_PROBE_CACHE_ROOT}/miopen-custom-cache"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMBA_DISABLE_JIT=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "\${HOME}" "\${AITER_CACHE_DIR}" "\${TRITON_CACHE_DIR}" "\${TORCHINDUCTOR_CACHE_DIR}" "\${MIOPEN_USER_DB_PATH}" "\${MIOPEN_CUSTOM_CACHE_DIR}" "${OUT_DIR}/logs"

HEAD="${SOURCE_DIR}/runs/${ENCODER}/mhfa_arcmargin_head.pt"
[[ -f "\${HEAD}" ]] || { echo "Missing head: \${HEAD}" >&2; exit 2; }
[[ -d "${SOURCE_DIR}/embeddings/${ENCODER}/vox1o" ]] || { echo "Missing vox1o embeddings" >&2; exit 2; }
[[ -d "${SOURCE_DIR}/embeddings/${ENCODER}/vox2_cohort" ]] || { echo "Missing vox2_cohort embeddings" >&2; exit 2; }

mkdir -p "${OUT_DIR}/runs/${ENCODER}" "${OUT_DIR}/embeddings/${ENCODER}"
link_or_keep() {
  local source="\$1"
  local target="\$2"
  if [[ -e "\${target}" && ! -L "\${target}" ]]; then
    echo "Refusing to replace non-symlink \${target}" >&2
    exit 2
  fi
  ln -sfn "\${source}" "\${target}"
}
link_or_keep "\${HEAD}" "${OUT_DIR}/runs/${ENCODER}/mhfa_arcmargin_head.pt"
link_or_keep "${SOURCE_DIR}/embeddings/${ENCODER}/vox1o" "${OUT_DIR}/embeddings/${ENCODER}/vox1o"
link_or_keep "${SOURCE_DIR}/embeddings/${ENCODER}/vox2_cohort" "${OUT_DIR}/embeddings/${ENCODER}/vox2_cohort"

echo "=== ${ENCODER} vox1_eh delta embed start \$(date -Is) job=\${SLURM_JOB_ID:-manual} ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_oeh_controller.log"
debug_args=()
if [[ "${DEBUG_EVENTS}" == "1" ]]; then
  debug_args=(--debug-events)
fi
set +e
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
  shard="${OUT_DIR}/embeddings/${ENCODER}/vox1_eh/shard_\$(printf '%02d' "\${gpu}")_of_08.pt"
  failures="\${shard%.pt}.failures.json"
  if [[ -s "\${shard}" && ! -s "\${failures}" ]]; then
    echo "skip existing \${shard}" | tee -a "${OUT_DIR}/logs/${ENCODER}_oeh_controller.log"
    continue
  fi
  rm -f "\${shard}" "\${failures}"
  env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=\${gpu} \\
    "${PYTHON_BIN}" -m spkreasoner.encoder_probe.train_score embed-online \\
      --encoder "${ENCODER}" \\
      --out-dir "${OUT_DIR}" \\
      --checkpoint "\${HEAD}" \\
      --split vox1_eh \\
      --shard-id "\${gpu}" \\
      --num-shards 8 \\
      --device cuda:0 \\
      --batch-size "${EMBED_BATCH_SIZE}" \\
      --log-every "${LOG_EVERY}" \\
      "\${debug_args[@]}" \\
      > "${OUT_DIR}/logs/${ENCODER}_embed_vox1_eh_rank\${gpu}.log" 2>&1 &
  pids+=(\$!)
  if [[ "${STAGGER_SECONDS}" != "0" ]]; then
    sleep "${STAGGER_SECONDS}"
  fi
done
rc=0
for pid in "\${pids[@]}"; do
  if ! wait "\${pid}"; then
    rc=1
  fi
done
set -e
if [[ "\${rc}" -ne 0 ]]; then
  echo "vox1_eh embed failed rc=\${rc}" >&2
  exit "\${rc}"
fi
echo "=== ${ENCODER} vox1_eh delta embed done \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_oeh_controller.log"

"${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import os
import torch
from spkreasoner.encoder_probe.data import load_stage6, vox1o_trials, vox1e_trials, vox1h_trials

encoder = os.environ.get("ENCODER_NAME", "${ENCODER}")
out_dir = Path("${OUT_DIR}")
cfg, _indexes = load_stage6()
o_trials = vox1o_trials(cfg)
e_trials = vox1e_trials(cfg)
h_trials = vox1h_trials(cfg)
o_utts = {trial["utt1"] for trial in o_trials} | {trial["utt2"] for trial in o_trials}
eh_utts = {trial["utt1"] for trial in e_trials} | {trial["utt2"] for trial in e_trials} | {trial["utt1"] for trial in h_trials} | {trial["utt2"] for trial in h_trials}
expected_delta = eh_utts - o_utts
root = out_dir / "embeddings" / encoder / "vox1_eh"
paths = sorted(root.glob("shard_*_of_08.pt"))
if len(paths) != 8:
    raise SystemExit(f"expected 8 vox1_eh shards, found {len(paths)} under {root}")
ids = []
failures = 0
for path in paths:
    payload = torch.load(path, map_location="cpu")
    failures += int(payload.get("num_failures", 0))
    ids.extend(str(utt_id) for utt_id in payload["utt_ids"])
    sidecar = path.with_suffix(".failures.json")
    if sidecar.exists():
        raise SystemExit(f"embedding failures sidecar exists: {sidecar}")
seen = set(ids)
missing = sorted(expected_delta - seen)
extra = sorted(seen - expected_delta)
duplicates = len(ids) - len(seen)
if failures or missing or extra or duplicates:
    raise SystemExit(
        f"bad vox1_eh embeddings: failures={failures} missing={len(missing)} extra={len(extra)} "
        f"duplicates={duplicates} first_missing={missing[:5]} first_extra={extra[:5]}"
    )
print({"event": "vox1_eh_validate", "encoder": encoder, "delta_utts": len(seen), "status": "ok"}, flush=True)
PY

for trial_set in vox1o vox1e vox1h; do
  echo "=== ${ENCODER} score \${trial_set} start \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_oeh_controller.log"
  env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=0 \\
    "${PYTHON_BIN}" -m spkreasoner.encoder_probe.train_score score-embeddings \\
      --encoder "${ENCODER}" \\
      --out-dir "${OUT_DIR}" \\
      --checkpoint "\${HEAD}" \\
      --trial-set "\${trial_set}" \\
      > "${OUT_DIR}/logs/${ENCODER}_score_\${trial_set}.log" 2>&1
done

echo "=== ${ENCODER} O/E/H scoring done \$(date -Is) ===" | tee -a "${OUT_DIR}/logs/${ENCODER}_oeh_controller.log"
EOF
}

run_container
