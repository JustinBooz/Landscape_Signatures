#!/usr/bin/env bash
# Native region discovery on an isolated-signal arm (v2/isolated_signal_recomputation_prereg.md §Downstream 2): the registered ViT-L
# discovery bound to the arm at runtime (iso_region_discovery.py / iso_region_runner.py). preflight → battery → fields (CPU) →
# regions (parallel nulls, physical GPU 1 = the 4090, 12 workers) → persist → compare; every stage keeps the discovery's own receipts.
set -u
ARM=${1:-iso}
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export ISO_ARM=$ARM PLACE_UNITS=partition PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$REPO/graph_pipeline/outputs_v2_vitl_$ARM
L=$REPO/v2_data/logs/iso_regions_${ARM}.log
say(){ echo "[iso-regions-$ARM $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
[ -f "$OUT/V2_ALIGNMENT_ATTESTED.marker" ] || { say "ABORT: alignment marker missing"; exit 2; }
for stage in preflight battery; do
  say "stage $stage"; CUDA_VISIBLE_DEVICES= "$PY" "$REPO/scripts/one_off/iso_region_discovery.py" $stage >>"$L" 2>&1 || { say "FAIL $stage"; exit 3; }
done
say "stage fields (CPU, gated)"
CUDA_VISIBLE_DEVICES= bash "$REPO/scripts/one_off/_gated_run.sh" 40 iso-regions-fields nice -n 10 "$PY" "$REPO/scripts/one_off/iso_region_discovery.py" fields >>"$L" 2>&1 || { say "FAIL fields"; exit 3; }
say "stage regions (parallel nulls on the 4090, 12 workers)"
CUDA_VISIBLE_DEVICES=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310 bash "$REPO/scripts/one_off/_gated_run.sh" 60 iso-regions-nulls nice -n 10 "$PY" "$REPO/scripts/one_off/iso_region_runner.py" regions --workers 12 >>"$L" 2>&1 || { say "FAIL regions"; exit 4; }
for stage in persist compare; do
  say "stage $stage"; CUDA_VISIBLE_DEVICES= bash "$REPO/scripts/one_off/_gated_run.sh" 60 iso-regions-$stage nice -n 10 "$PY" "$REPO/scripts/one_off/iso_region_discovery.py" $stage >>"$L" 2>&1 || { say "FAIL $stage"; exit 5; }
done
say "DONE — native region discovery on arm $ARM"
