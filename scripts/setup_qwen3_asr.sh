#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Clean install of the OFFICIAL Qwen3-ASR + Qwen3-ForcedAligner (word/char timestamps).
# RUN ON A LOGIN NODE (compute nodes have NO internet).
#
#   bash scripts/setup_qwen3_asr.sh
#
# Produces:
#   third_party/Qwen3-ASR/                 (code; gitignored)
#   models/qwen3_asr/Qwen3-ASR-1.7B/       (weights; gitignored)
#   models/qwen3_asr/Qwen3-ForcedAligner-0.6B/
#   .deps/reasoner/qwen_asr...             (package installed into the overlay)
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$( cd "$( dirname "${BASH_SOURCE[0]:-$0}" )/.." && pwd )"
source env.sh                       # sets $SIF, PYTHONPATH, HF_HOME, sources secrets.env (HF_TOKEN)
: "${SIF:?SIF unset — run on a node where 'module load PyTorch/...' set \$SIF}"

TP="$PWD/third_party";        mkdir -p "$TP"
WROOT="$PWD/models/qwen3_asr"; mkdir -p "$WROOT"

# 1) code (host git; login node has internet)
if [ ! -d "$TP/Qwen3-ASR/.git" ]; then
  git clone --depth 1 https://github.com/QwenLM/Qwen3-ASR.git "$TP/Qwen3-ASR"
else
  echo "[setup] Qwen3-ASR repo already present, skipping clone."
fi

# 2) weights + 3) package install — inside the container (login node + singularity has internet).
#    Confirm exact HF repo ids against the repo README if a download 404s.
singularity exec "$SIF" bash -lc '
  set -euo pipefail
  source env.sh
  export HF_HUB_ENABLE_HF_TRANSFER=1
  # ASR model (1.7B recommended for EN/ZH accuracy; swap to -0.6B for speed/memory)
  huggingface-cli download Qwen/Qwen3-ASR-1.7B           --local-dir "'"$WROOT"'/Qwen3-ASR-1.7B"
  # Forced aligner = the word/char timestamp engine
  huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B --local-dir "'"$WROOT"'/Qwen3-ForcedAligner-0.6B"
  # install the qwen_asr package into the .deps overlay (NOT editable; --target)
  pip install --no-build-isolation --target="$SPKREASONER_ROOT/.deps/reasoner" "'"$TP"'/Qwen3-ASR"
  # NOTE: flash-attn is recommended by Qwen for aligner SPEED but is a ROCm pain.
  #       Try WITHOUT it first (eager attention). Only build ROCm flash-attn if the aligner hard-requires it.
'

echo "[setup] done."
echo "[verify] singularity exec \$SIF bash -lc 'source env.sh && python3 -c \"import qwen_asr, os; print(qwen_asr.__file__)\"'"
echo "[weights] $WROOT/Qwen3-ASR-1.7B  +  $WROOT/Qwen3-ForcedAligner-0.6B"
