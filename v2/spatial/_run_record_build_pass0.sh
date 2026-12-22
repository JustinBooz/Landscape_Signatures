#!/bin/bash
# Stage-1 national per-viewpoint spatial record, PASS 0 at W4 (user rulings 2026-09-10 02:20 / 2026-09-11 09:45
# "ViT-L confirm chain and then spatial build" — chain landed 09-12; the 09-13 21:39 spatial freeze lifted
# 09-14 22:00). record_build.py plans block-stratified round-robin cells (any prefix = a complete coarse national
# layer), fetches each region's points from the registry's best source (national 2 m cloud fallback), encodes with
# the certified encode_windows.py (Utonia, bf16, 300k-voxel budget), writes per-cell parquet records to
# /media/jubooz/EXTERNAL_3/v2_spatial/records/level_W4/ and discards the points. Resumable per cell.
# Dry run 2026-09-15 10:05: W4 = 94,046 windows (18 GPU-h); pass 0 = 38,203 windows (7.4 GPU-h) covering 9.25 M frames.
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/sonata:/home/jubooz/landscape_signatures/tools/Concerto:/home/jubooz/landscape_signatures/tools/Utonia
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${GPU:-0}; ENV=spatial3d; [ "$GPU" = "0" ] && ENV=spatial3d_cu128
PY=/home/jubooz/anaconda3/envs/$ENV/bin/python
cd /home/jubooz/landscape_signatures/v2/spatial || exit 1
echo "=== $(date '+%F %T') record_build pass 0 start (levels ${LEVELS:-4}, GPU $GPU, env $ENV)"
CUDA_VISIBLE_DEVICES=$GPU $PY record_build.py --levels "${LEVELS:-4}" 2>&1 | /usr/bin/grep -vE 'Warning|warn'
rc=${PIPESTATUS[0]}
echo "=== $(date '+%F %T') RECORD_BUILD_END rc=$rc"
exit $rc
