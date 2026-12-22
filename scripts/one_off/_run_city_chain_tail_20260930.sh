#!/usr/bin/env bash
# Tail of the city substrate chain after the assembler fix of 2026-09-30 07:30 (lazy npz access made per-scene cost grow with
# shard size): fast assembly (8 workers, resumable, all shards under the patched code) -> sparse-format verification ->
# "chain complete" in the chain log (the city-experiments unit waits for that line).
set -uo pipefail
R=/home/jubooz/landscape_signatures; A=$R/graph_pipeline/attention_lane
PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
LOG=$R/v2_data/logs/city_chain_20260929.log
say(){ echo "[city-chain-tail $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export PYTHONWARNINGS=ignore TMPDIR=/media/jubooz/DISK_2/tmp
cd "$A"
say "=== assemble (fast, 8 workers, patched assembler) ==="; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY scene_graph_assemble_fast.py assemble --root "$ROOTDIR" --rule U8E8 --workers 8 >> "$LOG" 2>&1 || { say "assemble failed"; exit 1; }
NG=$(ls "$ROOTDIR"/graphs/*.receipt.json | wc -l); say "graph receipts: $NG"; [ "$NG" -ge 1619 ] || { say "REFUSED: $NG graph receipts"; exit 2; }
say "=== verify (sparse format, sampled exact atom join) ==="; OMP_NUM_THREADS=4 $PY scene_graph_verify_fast.py --root "$ROOTDIR" --rule U8E8 --sample 3 >> "$LOG" 2>&1 || { say "verification failed"; exit 1; }
say "chain complete; downstream per city is launched separately"
