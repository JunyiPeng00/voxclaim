#!/usr/bin/env bash
# Copy W2V-BERT SV assets from the (old) project_465002055 location into the current project_465002316
# spkreasoner tree, so the robustness experiment is self-contained. COPY (not move). ~13 GB.
set -uo pipefail

SRC=/scratch/project_465002055/junyi/sv/wespeaker_dev/wespeaker_hubert
EXP=$SRC/examples/voxceleb/v4_pruning
DST=/scratch/project_465002316/junyi/spkreasoner/third_party/w2vbert_sv
LOG=$DST/_copy.log

mkdir -p "$DST/mhfa_W2VB_ft_v5" "$DST/wespeaker_frontend"

ts() { date '+%F %T'; }
echo "[$(ts)] START copy -> $DST" | tee -a "$LOG"

# 1) trained SV model + config (2.2G)
echo "[$(ts)] (1/4) avg_model.pt + config.yaml" | tee -a "$LOG"
rsync -a --info=progress2 \
  "$EXP/exp/baseline_vox2/mhfa_W2VB_ft_v5/models" \
  "$EXP/exp/baseline_vox2/mhfa_W2VB_ft_v5/config.yaml" \
  "$DST/mhfa_W2VB_ft_v5/" >>"$LOG" 2>&1
echo "[$(ts)]   model rc=$?" | tee -a "$LOG"

# 2) pre-extracted embeddings (vox1 245M + vox2_dev 1.8G)
echo "[$(ts)] (2/4) embeddings (vox1 + vox2_dev)" | tee -a "$LOG"
rsync -a --info=progress2 \
  "$EXP/exp/baseline_vox2/mhfa_W2VB_ft_v5/embeddings" \
  "$DST/mhfa_W2VB_ft_v5/" >>"$LOG" 2>&1
echo "[$(ts)]   emb rc=$?" | tee -a "$LOG"

# 3) W2V-BERT-2.0 base model + conversion dir (8.7G) -- needed for re-extraction
echo "[$(ts)] (3/4) convert_w2vbert (w2v-bert-2.0 base ~8.7G)" | tee -a "$LOG"
rsync -a --info=progress2 "$EXP/convert_w2vbert" "$DST/" >>"$LOG" 2>&1
echo "[$(ts)]   base rc=$?" | tee -a "$LOG"

# 4) wespeaker w2vbert frontend code (0.4M)
echo "[$(ts)] (4/4) wespeaker frontend/wav2vecbert" | tee -a "$LOG"
rsync -a --info=progress2 "$SRC/wespeaker/frontend/wav2vecbert" "$DST/wespeaker_frontend/" >>"$LOG" 2>&1
echo "[$(ts)]   frontend rc=$?" | tee -a "$LOG"

echo "[$(ts)] sizes at destination:" | tee -a "$LOG"
du -sh "$DST"/* "$DST/mhfa_W2VB_ft_v5"/* 2>/dev/null | tee -a "$LOG"
echo "[$(ts)] DONE (copy complete)" | tee -a "$LOG"
