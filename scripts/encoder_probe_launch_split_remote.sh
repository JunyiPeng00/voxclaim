#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <split> <jobid:encoder> [<jobid:encoder> ...]" >&2
  exit 2
fi

SPLIT=$1
shift

OUT_DIR=${OUT_DIR:-/scratch/project_465002316/junyi/spkreasoner/outputs/encoder_probe}
PROJECT_ROOT=${PROJECT_ROOT:-/scratch/project_465002316/junyi/spkreasoner}
VOXPROFILE_DEPS=${VOXPROFILE_DEPS:-/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval}
VOXPROFILE_SRC=${VOXPROFILE_SRC:-/scratch/project_465002316/junyi/spktag/voxprofile/src}
PYTHON_BIN=${PYTHON_BIN:-/user-software/venv/pytorch/bin/python}
STORE_SEQUENCES=${STORE_SEQUENCES:-0}

mkdir -p "${OUT_DIR}/logs"

launch_split() {
  local pair=$1
  local jobid=${pair%%:*}
  local encoder=${pair#*:}
  local controller_log="${OUT_DIR}/logs/${encoder}_${SPLIT}_controller.log"
  local pid_file="${OUT_DIR}/logs/${encoder}_${SPLIT}_controller.pid"
  local node_file="${OUT_DIR}/logs/${encoder}_${SPLIT}_node.sh"
  local sequence_flag="--no-store-sequences"

  if [[ "${STORE_SEQUENCES}" == "1" ]]; then
    sequence_flag="--store-sequences"
  fi

  cat > "${node_file}" <<REMOTE
#!/usr/bin/env bash
set -u
module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
taskset -pc 0-64 \$\$ >/dev/null
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src:${VOXPROFILE_SRC}:${VOXPROFILE_DEPS}:\${PYTHONPATH:-}"
export out="${OUT_DIR}"
mkdir -p "\$out/logs"
echo "=== ${encoder} extract ${SPLIT} start \$(date -Is) ==="
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
  env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=\${gpu} singularity exec "\$SIF" ${PYTHON_BIN} -m spkreasoner.encoder_probe.extract --encoder "${encoder}" --out-dir "\$out" --split "${SPLIT}" --shard-id \${gpu} --num-shards 8 --device cuda:0 ${sequence_flag} > "\$out/logs/${encoder}_${SPLIT}_gpu\${gpu}.log" 2>&1 &
  pids+=("\$!")
done
status=0
for pid in "\${pids[@]}"; do
  if ! wait "\$pid"; then
    status=1
  fi
done
if [[ "\$status" -ne 0 ]]; then
  echo "=== ${encoder} extract ${SPLIT} failed \$(date -Is) ===" >&2
  exit "\$status"
fi
echo "=== ${encoder} extract ${SPLIT} done \$(date -Is) ==="
REMOTE
  chmod +x "${node_file}"

  echo "launching ${encoder} ${SPLIT} on job ${jobid}; controller log: ${controller_log}"
  nohup /usr/bin/srun --export=ALL --overlap --jobid="${jobid}" -n1 bash -lc "bash ${node_file}" > "${controller_log}" 2>&1 &
  echo "$!" > "${pid_file}"
}

for pair in "$@"; do
  launch_split "${pair}"
done
