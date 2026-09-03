#!/bin/bash
# Auto-resume s19 (paused 2026-06-08 to give backbone-parity's PCA full memory
# bandwidth). Parity phases A/B are independent of ws12; phase C waits on
# WS12_TIER1_DONE — so the moment parity reaches phase C is exactly when we want
# ws12 (s19) running again. SIGCONT s19 then. Fallback triggers: parity unit
# exits, or 16h elapse (don't strand s19 forever). Cap raised from 6h→16h
# 2026-06-08: parity still has vjepa2 pca512/1024 + vith pca1024 to go before
# phase C, so a 6h backstop would have resumed s19 mid-parity-B and re-created
# the very memory-bandwidth contention s19 was paused to avoid.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline || exit 1
source ../.env 2>/dev/null
S19=1944960
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
resume(){ kill -0 $S19 2>/dev/null && kill -CONT $S19 2>/dev/null \
  && echo "[$(date '+%F %T')] resumed s19 ($1)" >> s19_resume.log \
  && post ":arrow_forward: s19 (ws12) resumed — $1; parity had the cores for its PCA."; }
w=0
while [ $w -lt 57600 ]; do
  # phase C reached?
  grep -q "phase C waiting on WS12_TIER1_DONE" backbone_parity.log 2>/dev/null && { resume "parity reached phase C"; exit 0; }
  # parity lane gone (done or died)?
  systemctl --user is-active backbone-parity >/dev/null 2>&1 || { resume "parity lane exited"; exit 0; }
  sleep 300; w=$((w+300))
done
resume "16h cap"
