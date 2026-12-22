#!/usr/bin/env bash
# Third tail launch (2026-09-30 10:00): the verifier had the assembler's lazy-npz defect (per-row cost growing with shard size)
# and was restarted after materialising the arrays; assembly is complete (1,619 shards, 0 failed). Verification -> "chain complete".
set -uo pipefail
R=/home/jubooz/landscape_signatures; A=$R/graph_pipeline/attention_lane
PY=/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
LOG=$R/v2_data/logs/city_chain_20260929.log
say(){ echo "[city-chain-tail6 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export PYTHONWARNINGS=ignore TMPDIR=/media/jubooz/DISK_2/tmp OMP_NUM_THREADS=4
cd "$A"
NG=$(ls "$ROOTDIR"/graphs/*.receipt.json | wc -l); [ "$NG" -ge 1619 ] || { say "REFUSED: $NG graph receipts"; exit 2; }
say "=== verify (sparse format, sampled exact atom join; materialised arrays; 8 workers below 5,000 rows, then the 8 large shards one at a time) ==="; $PY -u scene_graph_verify_fast.py --root "$ROOTDIR" --rule U8E8 --sample 3 --workers 8 --big-rows 5000 --big-workers 1 >> "$LOG" 2>&1 || { say "verification failed"; exit 1; }
say "chain complete; downstream per city is launched separately"
