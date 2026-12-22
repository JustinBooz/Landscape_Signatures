#!/usr/bin/env bash
# Tail of the city substrate chain, second launch (2026-09-30 08:00) after the first tail was oom-killed at 07:26: the fast
# assembler needs about 4.7 MB of memory per shard row, so shards are scheduled by size (small ones eight-wide, 2,500–5,000
# rows two at a time, above 5,000 rows one at a time), then sparse-format verification, then "chain complete" in the chain log
# (the city-experiments unit waits for that line). Every phase is resumable (receipt-driven).
set -uo pipefail
R=/home/jubooz/landscape_signatures; A=$R/graph_pipeline/attention_lane
PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
LOG=$R/v2_data/logs/city_chain_20260929.log
say(){ echo "[city-chain-tail2 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export PYTHONWARNINGS=ignore TMPDIR=/media/jubooz/DISK_2/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$A"
say "=== assemble phase A: shards < 2,500 rows, 8 workers ==="; $PY -u scene_graph_assemble_fast.py assemble --root "$ROOTDIR" --rule U8E8 --workers 8 --max-rows 2500 >> "$LOG" 2>&1 || { say "assemble phase A failed"; exit 1; }
say "=== assemble phase B: 2,500-5,000 rows, 2 workers ==="; $PY -u scene_graph_assemble_fast.py assemble --root "$ROOTDIR" --rule U8E8 --workers 2 --min-rows 2500 --max-rows 5000 >> "$LOG" 2>&1 || { say "assemble phase B failed"; exit 1; }
say "=== assemble phase C: >= 5,000 rows, 1 worker ==="; $PY -u scene_graph_assemble_fast.py assemble --root "$ROOTDIR" --rule U8E8 --workers 1 --min-rows 5000 >> "$LOG" 2>&1 || { say "assemble phase C failed"; exit 1; }
NG=$(ls "$ROOTDIR"/graphs/*.receipt.json | wc -l); NF=$(/usr/bin/grep -c "FAILED" "$LOG"); say "graph receipts: $NG; FAILED lines in log: $NF"; [ "$NG" -ge 1619 ] || { say "REFUSED: $NG graph receipts"; exit 2; }
say "=== verify (sparse format, sampled exact atom join) ==="; OMP_NUM_THREADS=4 $PY -u scene_graph_verify_fast.py --root "$ROOTDIR" --rule U8E8 --sample 3 >> "$LOG" 2>&1 || { say "verification failed"; exit 1; }
say "chain complete; downstream per city is launched separately"
