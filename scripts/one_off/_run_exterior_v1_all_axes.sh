#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
REPO=$PWD
export SETTLE_S=60 OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
BASE=$REPO/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry
AX=$BASE/explanatory_axes_all_20260925
MAIN=$BASE/explanatory_axes_20260925
CACHE=$REPO/v2_data/caption_campaign/targeted/exterior_v1/combined_parent_terms/caption_terms_cache.parquet
exec >> "$REPO/v2_data/logs/exterior_v1_all_axes.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [ ! -f "$MAIN/semantic_k16.done.json" ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-language-axes-20260925.service || { echo 'Selected axis producer stopped before semantic K16';exit 1; }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 30 exterior-v1-all-axis-input "$PY" scripts/one_off/prepare_exterior_v1_all_axes.py run
bash scripts/one_off/_run_dino_explanatory_axes.sh stats --out "$AX"
bash scripts/one_off/_run_dino_explanatory_axes.sh fit --out "$AX"
bash scripts/one_off/_run_dino_explanatory_axes.sh snapshot --out "$AX" --cache "$CACHE"
bash scripts/one_off/_run_dino_explanatory_axes.sh semantic --out "$AX" --ranks 16,32,64,128
bash scripts/one_off/_run_dino_explanatory_axes.sh scales --out "$AX" --rank 64
