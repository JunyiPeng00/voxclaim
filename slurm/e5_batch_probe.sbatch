#!/bin/bash
#
# E5 batch-size throughput probe: measure s/step + VRAM at batch 64/128/256/512
# (mimo_audio, single GPU each, multi-worker DataLoader). Informs the 6-encoder retrain batch.
#
#   sbatch slurm/e5_batch_probe.sbatch

#SBATCH -J spkr-e5-batchprobe
#SBATCH -p standard-g
#SBATCH --account=project_465002316
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi250:8
#SBATCH --time=03:00:00
#SBATCH --output=logs/encoder_probe_retrain/out_%x_%j.txt
#SBATCH --error=logs/encoder_probe_retrain/err_%x_%j.txt

module purge
module load LUMI
module load PyTorch/2.6.0-rocm-6.2.4-python-3.12-singularity-20250404

set -euo pipefail

REPO="/scratch/project_465002316/junyi/spkreasoner"
DEPS="/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval"
PY="/user-software/venv/pytorch/bin/python"
OUT="${REPO}/outputs/encoder_probe_batchprobe"
mkdir -p "${OUT}/logs"

# background VRAM sampler on the host
( while true; do date -Is; rocm-smi --showmeminfo vram 2>/dev/null | grep -E "GPU\[[0-3]\].*Used"; sleep 60; done ) \
  > "${OUT}/logs/vram_sampler.log" 2>&1 &
SAMPLER_PID=$!

# gpu:batch:speakers_per_batch  (batch = spb x 4 utts)
PROBES=("0:64:16" "1:128:32" "2:256:64" "3:512:128")

pids=()
for probe in "${PROBES[@]}"; do
  IFS=: read -r gpu bs spb <<< "${probe}"
  env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
    ROCR_VISIBLE_DEVICES="${gpu}" WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 \
    singularity exec "$SIF" bash -c "
set -euo pipefail
cd '${REPO}'
export PYTHONPATH='${REPO}/src:${DEPS}'
CR=\"\${SLURM_TMPDIR:-/tmp}/e5_batchprobe_${gpu}_\${SLURM_JOB_ID:-manual}\"
export HOME=\"\$CR/home\" AITER_CACHE_DIR=\"\$CR/aiter\" TRITON_CACHE_DIR=\"\$CR/triton\"
export TORCHINDUCTOR_CACHE_DIR=\"\$CR/inductor\" MIOPEN_USER_DB_PATH=\"\$CR/miopen\" MIOPEN_CUSTOM_CACHE_DIR=\"\$CR/miopen-c\"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMBA_DISABLE_JIT=1 TOKENIZERS_PARALLELISM=false
mkdir -p \"\$HOME\" \"\$AITER_CACHE_DIR\" \"\$TRITON_CACHE_DIR\" \"\$TORCHINDUCTOR_CACHE_DIR\" \"\$MIOPEN_USER_DB_PATH\" \"\$MIOPEN_CUSTOM_CACHE_DIR\"
'${PY}' -m spkreasoner.encoder_probe.train_score train-online \
  --encoder mimo_audio \
  --out-dir '${OUT}/bs${bs}' \
  --device cuda:0 --distributed-backend gloo \
  --batch-size ${bs} --speakers-per-batch ${spb} --utterances-per-speaker 4 \
  --epochs 1 --epoch-iter-override 60 \
  --optimizer adamw --learning-rate 5e-4 --final-lr 5e-4 --weight-decay 1e-4 \
  --scale-ratio 1 --warm-up-epoch 1 --aam-margin 0 --initial-margin 0 --aam-scale 16 --num-avg 1 \
  --num-workers 6 --prefetch-factor 4 --aug-prob 0.6 --random-chunk-samples 48000 \
  --no-resume --log-every 5 --save-every 0
" > "${OUT}/logs/probe_bs${bs}.log" 2>&1 &
  pids+=($!)
done

rc=0
for pid in "${pids[@]}"; do
  wait "${pid}" || rc=1
done
kill "${SAMPLER_PID}" 2>/dev/null || true

# summarize s/step per probe
singularity exec "$SIF" bash -c "
cd '${REPO}'
'${PY}' - <<'PYEOF'
import json, glob
print('batch  steps  mean_s/step  s_per_sample')
for d in sorted(glob.glob('${OUT}/bs*/runs/mimo_audio/train_online_log.jsonl')):
    rows=[json.loads(l) for l in open(d)]
    bs=int(d.split('/bs')[1].split('/')[0])
    if len(rows)>=3:
        warm=rows[2:]
        dt=(warm[-1]['elapsed_seconds']-warm[0]['elapsed_seconds'])/max(1,warm[-1]['step']-warm[0]['step'])
        print(f'{bs:>5}  {rows[-1][\"step\"]:>5}  {dt:>10.2f}  {dt/bs*1000:>10.1f} ms')
PYEOF
" | tee "${OUT}/batch_probe_summary.txt"

echo "batch probe done rc=${rc}"
exit "${rc}"
