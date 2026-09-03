#!/usr/bin/env bash
# Statistical-rigor extension lane — s23 (effective-n) -> s24 (PERMANOVA) ->
# s22 (block-bootstrap CIs) per backbone, then the cross-backbone s22 pairs,
# then s21 (equivalence/MDE harvest). Pre-registration:
# config/stats_extension_preregistration.yaml.
#
# CPU-ONLY, strictly sequential (one job at a time — the 2026-06-08 F9 lesson:
# no parallel lanes). GATED on FINISH_ALL_DONE.marker so it never contends
# with the finish-all chain; SKIP_GATE=1 bypasses.
#
# Launch:   nohup bash _run_stats_extension.sh > /dev/null 2>&1 &
#   or:     systemd-run --user --unit=stats-ext -p ManagedOOMPreference=avoid \
#               bash /home/jubooz/landscape_signatures/graph_pipeline/_run_stats_extension.sh
# Log:      stats_extension.log     Marker: STATS_EXTENSION_DONE.marker
set -uo pipefail
cd "$(dirname "$0")"

LOG=stats_extension.log
MARKER=STATS_EXTENSION_DONE.marker
# systemd user units don't inherit the conda PATH — call the env python by
# absolute path (no `conda run`, which needs conda on PATH and fails rc=127).
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "=== stats-extension lane starting (pid $$) ==="
if [ "${SKIP_GATE:-0}" != "1" ]; then
  until [ -f FINISH_ALL_DONE.marker ]; do
    log "gate: waiting for FINISH_ALL_DONE.marker (sleep 300)"
    sleep 300
  done
fi
log "gate passed"

declare -A TAGS=( [7b]=native4096 [vith16plus]=native1280 [vjepa2]=native1664 )
FAILED=0

run_step() {  # run_step <desc> <env-variant> <cmd...>
  local desc="$1" variant="$2"; shift 2
  log "START $desc"
  LANDSCAPE_VARIANT="$variant" REDUCTION_TAG="${TAGS[$variant]}" \
    nice -n 10 "$PY" "$@" >> "$LOG" 2>&1
  local rc=$?
  log "END   $desc rc=$rc"
  if [ $rc -ne 0 ]; then FAILED=1; fi
  return 0   # keep the lane sequential-but-resilient; rc recorded
}

for V in 7b vith16plus vjepa2; do
  run_step "s23 neff_audit [$V]"   "$V" s23_neff_audit.py
  run_step "s24 permanova  [$V]"   "$V" s24_permanova.py
  run_step "s22 within     [$V]"   "$V" s22_bootstrap_ci.py --within
done

run_step "s22 pair 7b x vith16plus"        7b s22_bootstrap_ci.py --pair 7b vith16plus
run_step "s22 pair vith16plus x vjepa2"    7b s22_bootstrap_ci.py --pair vith16plus vjepa2
run_step "s22 pair 7b x vjepa2"            7b s22_bootstrap_ci.py --pair 7b vjepa2

run_step "s21 equivalence/MDE"             7b s21_equivalence_mde.py

if [ $FAILED -eq 0 ]; then
  date > "$MARKER"
  log "=== stats-extension lane COMPLETE (marker written) ==="
else
  date > "${MARKER}.FAILED"
  log "=== stats-extension lane FINISHED WITH FAILURES (see log; no clean marker) ==="
  exit 1
fi
