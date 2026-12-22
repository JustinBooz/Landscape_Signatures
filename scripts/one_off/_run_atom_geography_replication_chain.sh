#!/usr/bin/env bash
# Wait for the known live pooling/design units, then run the registered consumers.
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
DEST=graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/geographic_replication
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETTLE_S=10

wait_for_success() {
  local unit="$1"
  local state
  while :; do
    state=$(systemctl --user show "$unit" --property=ActiveState --value)
    case "$state" in
      active|activating|reloading) sleep 30 ;;
      inactive)
        test "$(systemctl --user show "$unit" --property=Result --value)" = success
        test "$(systemctl --user show "$unit" --property=MainPID --value)" = 0
        return 0 ;;
      *) printf '%s ended in %s; dependent analysis stopped\n' "$unit" "$state" >&2; return 1 ;;
    esac
  done
}

wait_for_success landscape-region-responses-full-20260923.service
wait_for_success landscape-atom-geography-pairs-v2-20260923.service
test -f "$DEST/../pooled_region_responses/complete.json"
test -f "$DEST/pairs/complete.json"

# Each consumer verifies the exact completed producer generations before using them.
scripts/one_off/_gated_run.sh 24 atom-geography-fields \
  "$PY" scripts/one_off/build_atom_geography_fields.py run >"$DEST/fields.log" 2>&1
scripts/one_off/_gated_run.sh 44 atom-geography-scores \
  /usr/bin/bash scripts/one_off/_run_atom_geography_scores_parallel.sh >"$DEST/scores.log" 2>&1
