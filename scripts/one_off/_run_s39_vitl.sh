#!/usr/bin/bash
# ViT-L arm of the regional-feature test (design note S0; user 2026-09-05 22:30). CPU only; enter through the gate.
# 1) s39b pools the corpus-wide region-SAE codes to frame level (top-64 per frame; used for motifs only);
# 2) s39c accumulates the UNTRUNCATED cell fields for all 32,768 region atoms by streaming the shard codes
#    (same FE-OLS residualization as ea_common.cell_fields; identity-tested), and writes elements + caption codes;
# 3) s39 runs the certified chain (fields step skips: its outputs exist).
set -uo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
LOG=/home/jubooz/landscape_signatures/v2_data/logs/s39_vitl.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""   # 2026-09-06 22:20: single-threaded BLAS — rc=139 segfaults at 6 threads beside the screener + caption extraction (host prior); the per-atom term step gains nothing from threads
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/regional_atoms
echo "[s39-vitl $(date '+%F %T')] START" >> "$LOG"
$PY s39b_region_codes_pool.py --K 64 --out "$OUT" >> "$LOG" 2>&1 || { echo "[s39-vitl $(date '+%F %T')] POOL FAILED rc=$?" >> "$LOG"; exit 2; }
$PY s39c_region_fields_stream.py --out "$OUT" >> "$LOG" 2>&1; rc=$?; [ $rc -ne 0 ] && { echo "[s39-vitl $(date "+%F %T")] FIELDS FAILED rc=$rc" >> "$LOG"; exit 3; }
$PY s39_regional_atoms.py all --variant 7b_v2 --n-perm 500 --codes "$OUT/fields/codes_frame_max64.npz" --out-dir "$OUT" --element-prefix vitl_region >> "$LOG" 2>&1
rc=$?
echo "[s39-vitl $(date '+%F %T')] END rc=$rc" >> "$LOG"
exit $rc
