#!/usr/bin/env bash
# Follow-up built into the chain: once the rolling feature store has a complete
# ledger with new-capture views, rerun the place-level instrument with the store
# (new-capture cells: persistence of the place profile; recovery with readouts
# fitted on existing cells only) and refresh the internal report. Re-runs after
# every later ledger whose sha differs from the last one it consumed.
set -uo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
STORE=/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102/features
OUT=/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102/spatial_map
mkdir -p "$OUT/logs"
exec >> "$OUT/logs/after_features.log" 2>&1
exec 8>"$OUT/.after_features.lock"
flock -n 8 || { echo "already running"; exit 2; }
LAST=""
while [[ ! -f "$STORE/STOP" ]]; do
  if [[ -f "$STORE/FEATURES_LATEST.json" ]]; then
    SHA=$(sha256sum "$STORE/FEATURES_LATEST.json" | cut -c1-16)
    VIEWS=$("$PY" -c "import json;print(json.load(open('$STORE/FEATURES_LATEST.json')).get('complete_views',0))")
    if [[ "$SHA" != "$LAST" && "$VIEWS" -gt 0 ]]; then
      echo "[$(date -u +%FT%TZ)] ledger $SHA with $VIEWS complete views; running spatial map with the store"
      bash scripts/one_off/_gated_run.sh 16 zug-spatial-after-features \
        env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PROJ_DATA=/home/jubooz/anaconda3/envs/baukultur_vpr/share/proj \
        "$PY" scripts/zug_wsl/spatial_map.py --widths 500 250 100 --threads 8 --store "$STORE" > "$OUT/logs/spatial_$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
      echo "[$(date -u +%FT%TZ)] spatial map exit=$?"
      "$PY" scripts/zug_wsl/report.py >> "$OUT/logs/report_$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
      LAST=$SHA
    fi
  fi
  sleep 300
done
echo "[$(date -u +%FT%TZ)] STOP present; exiting"
