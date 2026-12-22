#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
REPO=$PWD
export SETTLE_S=60 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
STORE=$REPO/v2_data/caption_campaign/targeted/exterior_v1
AX=$REPO/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/explanatory_axes_20260925
exec >> "$REPO/v2_data/logs/exterior_v1_language_axes.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [ ! -f "$REPO/v2_data/caption_campaign/targeted/exterior_v1_existing/EXISTING_TERMS_DONE.marker" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-existing-captions-20260925.service || { echo 'All-store caption evidence producer stopped';exit 1; }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 20 exterior-v1-parent-terms "$PY" scripts/one_off/combine_exterior_v1_caption_terms.py
while [ ! -f "$AX/fit.done.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-numerical-chain-20260925.service || { echo 'Numerical producer stopped without fit';exit 1; }
  sleep 45
done
bash scripts/one_off/_run_dino_explanatory_axes.sh snapshot --out "$AX" --cache "$STORE/combined_parent_terms/caption_terms_cache.parquet"
bash scripts/one_off/_run_dino_explanatory_axes.sh semantic --out "$AX" --ranks 16,32,64,128
bash scripts/one_off/_run_dino_explanatory_axes.sh scales --out "$AX" --rank 64
printf '%s\n' "$(date -Is) descriptive pole terms and spatial variance decomposition complete" > "$AX/LANGUAGE_AXES_DONE.marker"
