#!/usr/bin/env bash
# s07m bias-robust ID cross-check (DANCo + FisherS + PH-dim) per backbone.
# Pre-req primitives: rigor.py (tested, 44/44). Sibling of s07j.
#
# CPU-ONLY, strictly sequential. CHAINED AFTER the stats-extension lane: gates on
# BOTH FINISH_ALL_DONE.marker AND STATS_EXTENSION_DONE.marker so it never runs
# concurrently with finish-all or stats-ext (the 2026-06-08 F9 / concurrent-lane
# oversubscription lesson — one CPU lane at a time). SKIP_GATE=1 bypasses.
#
# Launch:  systemd-run --user --unit=s07m -p ManagedOOMPreference=avoid \
#               bash /home/jubooz/landscape_signatures/graph_pipeline/_run_s07m.sh
# Log:     s07m.log     Marker: S07M_DONE.marker
set -uo pipefail
cd "$(dirname "$0")"

LOG=s07m.log
MARKER=S07M_DONE.marker
# systemd user units don't inherit the conda PATH — call the env python by
# absolute path (no `conda run`, which needs conda on PATH and fails rc=127).
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "=== s07m lane starting (pid $$) ==="
if [ "${SKIP_GATE:-0}" != "1" ]; then
  until [ -f FINISH_ALL_DONE.marker ] && [ -f STATS_EXTENSION_DONE.marker ]; do
    log "gate: waiting for FINISH_ALL_DONE + STATS_EXTENSION_DONE (sleep 300)"
    sleep 300
  done
fi
log "gate passed"

declare -A TAGS=( [7b]=native4096 [vith16plus]=native1280 [vjepa2]=native1664 )
FAILED=0

for V in 7b vith16plus vjepa2; do
  log "START s07m [$V]"
  LANDSCAPE_VARIANT="$V" REDUCTION_TAG="${TAGS[$V]}" \
    nice -n 10 "$PY" s07m_id_extra.py >> "$LOG" 2>&1
  rc=$?
  log "END   s07m [$V] rc=$rc"
  [ $rc -ne 0 ] && FAILED=1
done

if [ $FAILED -eq 0 ]; then
  date > "$MARKER"
  log "=== s07m lane COMPLETE (marker written) ==="
else
  date > "${MARKER}.FAILED"
  log "=== s07m lane FINISHED WITH FAILURES (no clean marker) ==="
  exit 1
fi
