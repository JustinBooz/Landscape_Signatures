#!/usr/bin/env bash
# Four disjoint seasonal consumers; no change to any numerical estimator.
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
DEST=graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/geographic_replication
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
score_pids=()
trap 'for score_pid in "${score_pids[@]}"; do kill "$score_pid" 2>/dev/null || true; done; wait || true; exit 143' INT TERM
for score_season in 0 1 2 3; do
  "$PY" scripts/one_off/replicate_atom_geography.py score --seasons "$score_season" \
    >"$DEST/scores-season-$score_season.log" 2>&1 &
  score_pids+=("$!")
done
score_status=0
for score_pid in "${score_pids[@]}"; do
  if wait "$score_pid"; then :; else score_status=1; fi
done
trap - INT TERM
"$PY" scripts/one_off/render_atom_geography_replication.py
exit "$score_status"
