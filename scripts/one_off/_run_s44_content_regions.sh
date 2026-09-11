#!/usr/bin/env bash
# _run_s44_content_regions.sh — content regionalization chain (v2/content_regionalization_prereg.md, user ruling
# 2026-09-11 ~11:45 "Proceed"): per frame F3 (primary), FD, RAW → fields → regions. Strict-sequential, artifact-
# gated, resumable; CPU only (8 threads). `regions` refuses without a sha-pinned battery PASS marker.
# Launch: systemd-run --user --unit=s44-regions -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures \
#   /usr/bin/bash scripts/one_off/_gated_run.sh 30 s44-regions /usr/bin/bash scripts/one_off/_run_s44_content_regions.sh
set -u
REPO=/home/jubooz/landscape_signatures; PIPE=$REPO/graph_pipeline; cd "$PIPE" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=$PIPE/outputs_v2_7b/content_regions
LOG=$REPO/v2_data/logs/s44_content_regions.log
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 PYTHONUNBUFFERED=1
say(){ echo "[s44-chain $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; return 0; }
die(){ say "FATAL: $1"; post ":x: s44 content regions ABORTED: $1"; exit 1; }
step(){ local name=$1 art=$2; shift 2
  if [ -s "$art" ]; then say "SKIP  $name — present"; return 0; fi
  say "START $name"; nice -n 10 "$@" >>"$LOG" 2>&1 || die "$name failed — see $LOG"
  [ -s "$art" ] || die "$name rc=0 but artifact missing: $art"; say "DONE  $name"; }
[ -f "$PIPE/outputs_synthetic/content_regions_battery/CONTENT_REGIONS_CERTIFIED.marker" ] || die "battery marker missing"
for FR in F3 FD RAW; do
  step "fields $FR"  "$OUT/$FR/fields.npz"      "$PY" s44_content_regions.py fields  --frame $FR
  step "regions $FR" "$OUT/$FR/regions.parquet" "$PY" s44_content_regions.py regions --frame $FR
  W=$(python3 -c "import json;print(json.load(open('$OUT/$FR/meta.json')).get('working_rung'))" 2>/dev/null)
  post ":white_check_mark: s44 content regions $FR done — working rung $W ($OUT/$FR/report.md)"
done
touch "$OUT/CONTENT_REGIONS_DONE.marker"
say "DONE — content regions (F3, FD, RAW)"
