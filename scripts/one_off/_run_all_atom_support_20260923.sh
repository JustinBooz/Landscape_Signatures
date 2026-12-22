#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PYTHON=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/geographic_replication/all_atom_support
pids=()
for season in 0 1 2 3; do
  "$PYTHON" scripts/one_off/audit_all_atom_geographic_support.py --seasons "$season" > "$OUT/production-s${season}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$PYTHON" scripts/one_off/finalize_all_atom_geographic_support.py
