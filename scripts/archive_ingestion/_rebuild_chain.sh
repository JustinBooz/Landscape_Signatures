#!/usr/bin/bash
# Rebuild chain (2026-08-13, user-authorized): untruncated appearance features
# end to end. rc-GATED at every stage; aborts loudly.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/rebuild_chain.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say() { echo "[rebuild $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
run() { local name="$1"; shift
  say "START $name"
  "$@" >> "$LOG" 2>&1
  local rc=$?
  say "END $name rc=$rc"
  [ $rc -ne 0 ] && say "ABORT at $name" && exit 1
  return 0
}
say "=== rebuild chain (untruncated features) ==="
run certify env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 OMP_NUM_THREADS=8 \
  OPENBLAS_NUM_THREADS=1 "$PY" "$GP/s27_segment.py" --stage certify-zones
/usr/bin/grep -q '"certified": true' "$GP/dimzones_battery.json" || { say "ABORT: not certified"; exit 1; }
for spec in "7b_v2 native4096 outputs_v2_7b" "aim_v2 native4096 outputs_v2_aim" "vjepa2_v2 native1664 outputs_v2_vjepa2"; do
  set -- $spec
  rm -f "$GP/$3/variety_field/$2/dimzones_assignment.parquet"
  run zones_$1 env LANDSCAPE_VARIANT=$1 REDUCTION_TAG=$2 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" "$GP/s27_segment.py" --stage zones
done
run kstar env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s27_kstar_terminal.py"
say "terminal walks done — sampler + extraction + identity follow after USER-visible bound readout"
say "=== chain paused before sample redraw (bound must be read from kstar_terminal.json) ==="
