#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
ROOT=$PWD
OUT=$ROOT/graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry
AX=$OUT/explanatory_axes_20260925
CACHE=$ROOT/v2_data/caption_campaign/targeted/exterior_v1/combined_parent_terms/caption_terms_cache.parquet
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=45
exec >> "$ROOT/v2_data/logs/atom_field_fast_axes.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
while [[ ! -s "$OUT/complete.json" ]]; do
  systemctl --user is-active --quiet atom-field-fast-chain-20260925.service || {
    echo 'Compact geometry stopped before completion'; exit 1;
  }
  sleep 45
done
bash scripts/one_off/_run_dino_explanatory_axes.sh prepare --variant vitl_maskaware_regionmean_v2 --out "$AX"
bash scripts/one_off/_run_dino_explanatory_axes.sh stats --out "$AX"
bash scripts/one_off/_run_dino_explanatory_axes.sh fit --out "$AX"
bash scripts/one_off/_run_dino_explanatory_axes.sh snapshot --out "$AX" --cache "$CACHE"
bash scripts/one_off/_run_dino_explanatory_axes.sh semantic --out "$AX" --ranks 16,32,64
echo "Mask-aware region-mean numeric and caption-term axes ready $(date -Is)"
