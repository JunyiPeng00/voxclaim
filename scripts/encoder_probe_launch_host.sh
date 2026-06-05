#!/usr/bin/env bash
set -euo pipefail

OUT_DIR=${OUT_DIR:-/scratch/project_465002316/junyi/spkreasoner/outputs/encoder_probe}
PROJECT_ROOT=${PROJECT_ROOT:-/scratch/project_465002316/junyi/spkreasoner}
VOXPROFILE_DEPS=${VOXPROFILE_DEPS:-/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval}
MAX_STEPS=${MAX_STEPS:-10000}

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <jobid:encoder> [<jobid:encoder> ...]" >&2
  exit 2
fi

mkdir -p "${OUT_DIR}/logs"

launch_encoder() {
  local pair=$1
  local jobid=${pair%%:*}
  local encoder=${pair#*:}
  local log_file="${OUT_DIR}/logs/${encoder}_controller.log"
  local pid_file="${OUT_DIR}/logs/${encoder}_controller.pid"
  local node_file="${OUT_DIR}/logs/${encoder}_node.sh"

  cat > "${node_file}" <<REMOTE
#!/usr/bin/env bash
set -euo pipefail
module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
taskset -pc 0-64 \$\$ >/dev/null
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src:${VOXPROFILE_DEPS}:\${PYTHONPATH:-}"
export ENCODER_PROBE_CACHE_ROOT="/tmp/encoder_probe_${encoder}_\${SLURM_JOB_ID}_\${SLURM_STEP_ID:-step}"
export HOME="\$ENCODER_PROBE_CACHE_ROOT/home"
export AITER_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/aiter"
export TRITON_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/torchinductor"
export MIOPEN_USER_DB_PATH="\$ENCODER_PROBE_CACHE_ROOT/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="\$ENCODER_PROBE_CACHE_ROOT/miopen-custom-cache"
mkdir -p "\$HOME" "\$AITER_CACHE_DIR" "\$TRITON_CACHE_DIR" "\$TORCHINDUCTOR_CACHE_DIR" "\$MIOPEN_USER_DB_PATH" "\$MIOPEN_CUSTOM_CACHE_DIR" outputs/encoder_probe/logs

for split in vox1o vox2_cohort vox2_train; do
  echo "=== ${encoder} extract \${split} start \$(date -Is) ==="
  for gpu in 0 1 2 3 4 5 6 7; do
    env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=\${gpu} singularity exec "\$SIF" /user-software/venv/pytorch/bin/python -m spkreasoner.encoder_probe.extract --encoder "${encoder}" --out-dir "${OUT_DIR}" --split "\${split}" --shard-id "\${gpu}" --num-shards 8 --device cuda:0 > "outputs/encoder_probe/logs/${encoder}_\${split}_gpu\${gpu}.log" 2>&1 &
  done
  wait
  echo "=== ${encoder} extract \${split} done \$(date -Is) ==="
done

echo "=== ${encoder} phase1 start \$(date -Is) ==="
env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=0 singularity exec "\$SIF" /user-software/venv/pytorch/bin/python -m spkreasoner.encoder_probe.train_score phase1 --encoder "${encoder}" --out-dir "${OUT_DIR}"
echo "=== ${encoder} train start \$(date -Is) ==="
env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=0 singularity exec "\$SIF" /user-software/venv/pytorch/bin/python -m spkreasoner.encoder_probe.train_score train --encoder "${encoder}" --out-dir "${OUT_DIR}" --max-steps "${MAX_STEPS}"
echo "=== ${encoder} score start \$(date -Is) ==="
env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=0 singularity exec "\$SIF" /user-software/venv/pytorch/bin/python -m spkreasoner.encoder_probe.train_score score --encoder "${encoder}" --out-dir "${OUT_DIR}"
echo "=== ${encoder} all done \$(date -Is) ==="
REMOTE
  chmod +x "${node_file}"

  echo "launching ${encoder} on job ${jobid}; controller log: ${log_file}"
  nohup /usr/bin/srun --export=ALL --overlap --jobid="${jobid}" -n1 bash -lc "bash ${node_file}" > "${log_file}" 2>&1 &
  echo "$!" > "${pid_file}"
}

for pair in "$@"; do
  launch_encoder "${pair}"
done
