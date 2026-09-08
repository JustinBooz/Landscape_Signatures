#!/usr/bin/bash
# ViT-L arm of the regional-feature test on the REFIT region-SAE codes (user 2026-09-06 17:40: "Refit 20 epochs and
# re-score"). Same chain as _run_s39_vitl.sh with the `_e20` config; requires the patch lane's REGION_SAE_DONE on the
# refit and wipes the provisional 2-epoch outputs first (superseded results are deleted, never annotated).
# CPU only; single-threaded BLAS (rc=139 prior); enter through the gate: _gated_run.sh 40 s39-vitl-e20 bash <this>.
set -uo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
LOG=/home/jubooz/landscape_signatures/v2_data/logs/s39_vitl_e20.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CONFIG=${S39_CONFIG:-lattice8_vitl_m32768_k64_s0_e20}
OUT=${S39_OUT:-/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/regional_atoms}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
echo "[s39-vitl-e20 $(date '+%F %T')] START config=$CONFIG out=$OUT" >> "$LOG"
[ -f outputs_v2_vitl/region_sae/$CONFIG/score_meta.json ] || { echo "[s39-vitl-e20 $(date '+%F %T')] REFUSED: no score_meta for $CONFIG" >> "$LOG"; exit 4; }
if [ -d "$OUT" ] && [ ! -f "$OUT/.config_$CONFIG" ]; then
  echo "[s39-vitl-e20 $(date '+%F %T')] wiping provisional outputs of the previous config" >> "$LOG"
  rm -rf "$OUT"; mkdir -p "$OUT"; touch "$OUT/.config_$CONFIG"
fi
mkdir -p "$OUT"; touch "$OUT/.config_$CONFIG"
$PY s39b_region_codes_pool.py --K 64 --config "$CONFIG" --out "$OUT" >> "$LOG" 2>&1; rc=$?; [ $rc -ne 0 ] && { echo "[s39-vitl-e20 $(date '+%F %T')] POOL FAILED rc=$rc" >> "$LOG"; exit 2; }
$PY s39_regional_atoms.py units --variant 7b_v2 --out-dir "$OUT" >> "$LOG" 2>&1; rc=$?; [ $rc -ne 0 ] && { echo "[s39-vitl-e20 $(date "+%F %T")] UNITS FAILED rc=$rc" >> "$LOG"; exit 5; }
$PY s39c_region_fields_stream.py --config "$CONFIG" --out "$OUT" >> "$LOG" 2>&1; rc=$?; [ $rc -ne 0 ] && { echo "[s39-vitl-e20 $(date '+%F %T')] FIELDS FAILED rc=$rc" >> "$LOG"; exit 3; }
$PY s39_regional_atoms.py all --variant 7b_v2 --n-perm 500 --codes "$OUT/fields/codes_frame_max64.npz" --out-dir "$OUT" --element-prefix vitl_region >> "$LOG" 2>&1; rc=$?
echo "[s39-vitl-e20 $(date '+%F %T')] END rc=$rc" >> "$LOG"
exit $rc
