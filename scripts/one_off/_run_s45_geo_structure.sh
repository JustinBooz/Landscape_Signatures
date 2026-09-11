#!/usr/bin/env bash
# _run_s45_geo_structure.sh — the other routes to geographic structure (user 2026-09-11 "Can we try all of these?"):
# types → boundaries (womble + known-boundary test) → subspace (long/short-range axes) → composition (atom incidence).
# CPU, 8 threads, strict-sequential, artifact-gated. Launch:
#   systemd-run --user --unit=s45-geo -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures \
#     /usr/bin/bash scripts/one_off/_gated_run.sh 30 s45-geo /usr/bin/bash scripts/one_off/_run_s45_geo_structure.sh
set -u
REPO=/home/jubooz/landscape_signatures; PIPE=$REPO/graph_pipeline; cd "$PIPE" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=$PIPE/outputs_v2_7b/content_regions
LOG=$REPO/v2_data/logs/s45_geo_structure.log
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 PYTHONUNBUFFERED=1
say(){ echo "[s45-chain $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; return 0; }
die(){ say "FATAL: $1"; post ":x: s45 geo-structure ABORTED: $1"; exit 1; }
step(){ local name=$1 art=$2; shift 2
  if [ -s "$art" ]; then say "SKIP  $name — present"; return 0; fi
  say "START $name"; nice -n 10 "$@" >>"$LOG" 2>&1 || die "$name failed — see $LOG"
  [ -s "$art" ] || die "$name rc=0 but artifact missing: $art"; say "DONE  $name"; post ":white_check_mark: s45 $name done"; }
step "types F3"       "$OUT/F3_types/report.md"       "$PY" s45_geo_structure.py types       --frame F3
step "boundaries F3"  "$OUT/F3_boundaries/report.md"  "$PY" s45_geo_structure.py boundaries  --frame F3
step "subspace F3"    "$OUT/F3_short/report.md"       "$PY" s45_geo_structure.py subspace    --frame F3 --n-null 60
step "composition"    "$OUT/composition/report.md"    "$PY" s45_geo_structure.py composition --n-null 100
say "DONE — s45 geo structure"
