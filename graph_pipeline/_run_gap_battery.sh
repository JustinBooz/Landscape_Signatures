#!/bin/bash
# Manifold-null gap CERTIFICATION battery — V2, mode-persistence readout
# (gap_manifold_null_spec.md V2, registered 2026-06-07 after the v1 dispersion
# readout failed certification on power). Full-scale (n=150k) known-answer run:
#   continuum1d      -> gapv2_quiet_on_true_continuum     must PASS (regression)
#   humpedcontinuum  -> gapv2_fires_on_density_humps      must PASS (discriminator)
#   rampcontinuum    -> gapv2_quiet_on_monotone_ramp      must PASS (variation!=modes)
#   blobs12          -> gapv2_blobs_context               INFO only (support modes are
#                       invisible to a support-preserving null by logical necessity —
#                       H0/HDBSCAN own that case; v1's blobs target was mis-specified)
# All three REQUIRED PASS ==> touch GAP_BATTERY_CERTIFIED.marker (gates the
# verdict-refresh lane). CPU-forced by the harness; niced below pipeline lanes.
# NOTE the battery report file is regenerated per invocation — after this run it
# reflects the certification scope; the 2026-06-05 full-suite numbers remain
# recorded in the living docs.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=gap_battery.log
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

mark "=== gap-statistic V2 (mode-persistence) certification battery (PID $$) ==="
ionice -c2 -n7 nice -n15 $CONDA run --no-capture-output -n baukultur_vpr \
  python synthetic_validation.py --scale full \
  --datasets blobs12,continuum1d,humpedcontinuum,rampcontinuum > gap_battery_run.log 2>&1
rc=$?
mark "battery rc=$rc"
REP=outputs_synthetic/synthetic_validation_report.md
ok=1; rows=""
for c in gapv2_quiet_on_true_continuum \
         gapv2_fires_on_density_humps \
         gapv2_quiet_on_monotone_ramp; do
  line=$(grep "| $c |" "$REP" 2>/dev/null | head -1)
  rows="$rows\n$line"
  echo "$line" | grep -q '\*\*PASS\*\*' || ok=0
done
mark "certification rows:$rows"
if [ $rc -eq 0 ] && [ $ok -eq 1 ]; then
  touch GAP_BATTERY_CERTIFIED.marker
  mark "=== V2 CERTIFIED — marker touched ==="
  post ":white_check_mark: Mode-persistence gap (V2) CERTIFIED — continuum quiet, density humps fire, unimodal ramp quiet (full-scale battery). Verdict-refresh lane unblocked."
else
  mark "=== V2 NOT certified (rc=$rc, all_pass=$ok) ==="
  post ":x: Mode-persistence gap (V2) NOT certified (rc=$rc) — see gap_battery_run.log + $REP. Verdict refresh stays blocked; gap stays descriptor-only."
fi
