#!/usr/bin/env bash
# Production trigger for the direct WSL-type alignment test (all Zug photographs).
# Whenever the rolling feature store publishes a ledger with MORE captures complete
# in both encoders than the last evaluated snapshot, freeze a new versioned snapshot
# (named by the ledger's snapshot id and time), run the corrected direct test on
# the full existing corpus plus that snapshot, and refresh the internal report.
# Nothing is re-extracted or discarded: snapshots are additive and receipted.
set -uo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
STORE=/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102/features
OUT=/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102/direct_alignment
mkdir -p "$OUT/logs"
exec >> "$OUT/logs/after_features.log" 2>&1
exec 8>"$OUT/.after_features.lock"
flock -n 8 || { echo "already running"; exit 2; }
LAST_CAPTURES=$("$PY" - <<'PY'
import json, glob, os
best = 0
for p in glob.glob('/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102/new_images/snapshot_*/SNAPSHOT.json'):
    if os.path.exists(os.path.join(os.path.dirname(p), 'comparison', 'DEVELOPMENT_COMPARISON.json')):
        best = max(best, json.load(open(p)).get('captures', 0))
print(best)
PY
)
echo "[$(date -u +%FT%TZ)] watcher started; last evaluated snapshot had $LAST_CAPTURES captures"
while [[ ! -f "$STORE/STOP" ]]; do
  if [[ -f "$STORE/FEATURES_LATEST.json" ]]; then
    read -r CAPTURES SNAPID < <("$PY" -c "import json;d=json.load(open('$STORE/FEATURES_LATEST.json'));print(d.get('complete_captures',0),(d.get('snapshot') or {}).get('snapshot_id','nosnap'))")
    if [[ "$CAPTURES" -gt "$LAST_CAPTURES" ]]; then
      NAME="snapshot_${SNAPID}_$(date -u +%Y%m%dT%H%MZ)"
      echo "[$(date -u +%FT%TZ)] ledger has $CAPTURES complete captures (> $LAST_CAPTURES); freezing $NAME and running the direct test"
      bash scripts/one_off/_gated_run.sh 16 zug-direct-alignment \
        env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$PY" scripts/zug_wsl/direct_alignment.py --store "$STORE" --snapshot "$NAME" --boot 500 --threads 4 > "$OUT/logs/direct_$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
      rc=$?
      echo "[$(date -u +%FT%TZ)] direct test exit=$rc"
      if [[ $rc -eq 0 ]]; then
        LAST_CAPTURES=$CAPTURES
        "$PY" scripts/zug_wsl/report.py >> "$OUT/logs/report_$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
      fi
    fi
  fi
  sleep 300
done
echo "[$(date -u +%FT%TZ)] STOP present; watcher exits"
