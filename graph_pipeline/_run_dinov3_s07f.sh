#!/bin/bash
# DINOv3-pair closeout: the s07f config scoreboard (within-backbone quality
# pillars; the cross-backbone partition story is owned by s07l). Run now to
# close the DINOv3 pair without waiting on V-JEPA; GATE 4 will re-run it later
# (harmlessly, then including the vjepa2 configs).
set -u
cd "$(dirname "$0")"
source ../.env 2>/dev/null
C=/home/jubooz/anaconda3/condabin/conda
log(){ echo "[s07f $(date '+%F %T')] $*" | tee -a dinov3_s07f.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
log "start"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 ionice -c2 -n6 nice -n12 \
  $C run --no-capture-output -n baukultur_vpr python -m s07f_config_benchmark \
  > dinov3_s07f.log 2>&1; rc=$?
log "s07f rc=$rc"
CC=outputs/canonical_config.json
if [ $rc -eq 0 ] && [ -f "$CC" ]; then
  post ":bar_chart: DINOv3 closeout: s07f config scoreboard done — $(python3 -c "import json;c=json.load(open('$CC'));print('canonical='+str(c.get('canonical_config', c)))" 2>/dev/null | cut -c1-160)"
else
  post ":x: s07f failed (rc=$rc) — see dinov3_s07f.log"
fi
log "DONE"; touch DINOV3_S07F_DONE.marker
