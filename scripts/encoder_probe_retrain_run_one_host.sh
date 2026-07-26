#!/usr/bin/env bash

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404
singularity shell "$SIF" <<'EOF'
exit
EOF

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  encoder_probe_retrain_run_one_host.sh --jobid JOBID --mode gate|smoke|full --encoder NAME [node-runner options]
EOF
}

JOBID=""
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobid) JOBID="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "${JOBID}" ]]; then
  usage
  exit 2
fi

PROJECT_ROOT="${PROJECT_ROOT:-/scratch/project_465002316/junyi/spkreasoner}"
NODE_RUNNER="${PROJECT_ROOT}/scripts/encoder_probe_retrain_node.sh"

echo "launching encoder-probe retrain node runner on job ${JOBID}: ${ARGS[*]}"
/usr/bin/srun --export=ALL --overlap --jobid="${JOBID}" -n1 bash "${NODE_RUNNER}" "${ARGS[@]}"
