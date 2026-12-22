#!/usr/bin/env bash
# Dedicated, resumable mask-v1 numerical rebuild. Never consumes incomplete reconstruction.
set -euo pipefail
cd /home/jubooz/landscape_signatures
REPO=$PWD
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=$REPO/graph_pipeline/outputs_v2_vitl_exterior_v1_geometry
AX=$OUT/explanatory_axes_20260925
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60 CAPTION_NOTIFY=0
exec >> "$REPO/v2_data/logs/exterior_v1_numerical_chain.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
echo "Waiting for primary reconstruction $(date -Is)"
while [ ! -s graph_pipeline/outputs_v2_vitl_exterior_v1_primary/complete.json ]; do
  systemctl --user is-active --quiet vitl-exterior-v1-reconstruct-20260925.service || { echo 'Reconstruction stopped without complete receipt'; exit 1; }
  sleep 45
done
bash scripts/one_off/_gated_run.sh 35 exterior-v1-dense "$PY" scripts/one_off/prepare_exterior_v1_geometry_variant.py run
bash scripts/one_off/_gated_run.sh 12 exterior-v1-audit "$PY" scripts/one_off/audit_exterior_v1_geometry_variant.py
bash scripts/one_off/_gated_run.sh 30 exterior-v1-axis-input "$PY" scripts/one_off/prepare_exterior_v1_axis_geometry.py run
bash scripts/one_off/_run_dino_explanatory_axes.sh stats --out "$AX"
bash scripts/one_off/_run_dino_explanatory_axes.sh fit --out "$AX"
echo "Native numerical axes ready $(date -Is)"
bash scripts/one_off/_gated_run.sh 50 exterior-v1-full-geometry bash scripts/one_off/_run_exterior_v1_full_geometry.sh exterior_v1 full 1
cd graph_pipeline
bash ../scripts/one_off/_gated_run.sh 30 exterior-v1-cross-paradigm env LANDSCAPE_VARIANT=vitl_exterior_v1_v2 REDUCTION_TAG=native1024 CUDA_VISIBLE_DEVICES= "$PY" -m s07h_cross_paradigm
printf '%s\n' "$(date -Is) numerical geometry and coequal cluster comparison finished" > "$OUT/NUMERICAL_CHAIN_DONE.marker"
