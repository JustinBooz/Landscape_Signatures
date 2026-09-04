#!/usr/bin/bash
# Claim-age watchdog for the ViT-L patch stream (2026-09-03 22:05, after W0 deadlocked 4 h in its
# decode pipeline): every 5 min, any claim older than MAX_MIN whose pid is alive is killed (-9, with
# its decode children); the owning launcher loop restarts the worker and the stale claim is taken
# over. Largest shard (20k rows) takes <= ~21 min at the slowest worker rate.
R=/home/jubooz/landscape_signatures; C=$R/graph_pipeline/outputs_v2_vitl/claims; L=$R/v2_data/logs/vitl_patch_stream.log
MAX_MIN=${MAX_MIN:-45}
while :; do
  for f in "$C"/*.claim; do
    [ -f "$f" ] || continue
    age=$(( ( $(date +%s) - $(stat -c %Y "$f") ) / 60 ))
    [ "$age" -ge "$MAX_MIN" ] || continue
    pid=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('pid',''))" "$f" 2>/dev/null)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "[vitl-watchdog $(date '+%m-%d %H:%M:%S')] claim $(basename "$f" .claim) held ${age} min by live pid $pid — killing (deadlock guard)" >> "$L"
      pkill -9 -P "$pid" 2>/dev/null; kill -9 "$pid" 2>/dev/null
    fi
  done
  /usr/bin/grep -q "=== ALL DONE ===" "$L" && exit 0
  sleep 300
done
