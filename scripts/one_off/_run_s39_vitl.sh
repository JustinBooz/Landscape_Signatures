#!/usr/bin/bash
# ViT-L arm of the regional-feature test (design note S0, "ViT-L/DINO when the region SAEs land"; user 2026-09-05 22:30).
# 1) s39b pools the corpus-wide region-SAE codes to frame level (read-only on DISK_1, checkpointed per shard);
# 2) s39 runs the certified chain on them with the 7B anchor's manifest/selector/units. CPU only; enter through the gate.
set -uo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
LOG=/home/jubooz/landscape_signatures/v2_data/logs/s39_vitl.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 CUDA_VISIBLE_DEVICES=""
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/regional_atoms
echo "[s39-vitl $(date '+%F %T')] START" >> "$LOG"
$PY s39b_region_codes_pool.py --K 64 --out "$OUT" >> "$LOG" 2>&1 || { echo "[s39-vitl $(date '+%F %T')] POOL FAILED rc=$?" >> "$LOG"; exit 2; }
$PY s39_regional_atoms.py all --variant 7b_v2 --n-perm 500 --codes "$OUT/fields/codes_frame_max64.npz" --out-dir "$OUT" --element-prefix vitl_region >> "$LOG" 2>&1
rc=$?
echo "[s39-vitl $(date '+%F %T')] END rc=$rc" >> "$LOG"
exit $rc
