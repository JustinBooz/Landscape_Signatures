#!/usr/bin/env bash
# Event stream for the multilevel-axes lane (one stdout line per event; used by the session's Monitor tool):
# new or changed RC files, unit state changes, GPU slot TAKE/RELEASE, stage done/refused/waits lines, and failure
# signatures in the lane logs. Exits when every unit given in UNITS has left the active state.
set -u
R=/home/jubooz/landscape_signatures; GEN=${GEN:-mlaxes_20261002}
OUT=$R/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002; [ "$GEN" = mlaxes_smoke ] && OUT=$R/graph_pipeline/outputs_v2_vitl_multilevel_axes_smoke
UNITS=${UNITS:-"mlaxes-20261002-prep mlaxes-20261002-bench"}
LOGS="$R/v2_data/logs/${GEN}_prep.log $R/v2_data/logs/${GEN}_bench.log $R/v2_data/logs/${GEN}_moments.log $R/v2_data/logs/mlaxes_20261002_gpu_slot.log ${EXTRA_LOGS:-}"
declare -A RCSEEN STATE
for f in "$OUT"/rc/*.rc; do [ -f "$f" ] && RCSEEN[$f]=$(cat "$f"); done
for u in $UNITS; do STATE[$u]=$(systemctl --user is-active "$u" 2>/dev/null); done
for l in $LOGS; do touch "$l"; done
tail -n0 -F $LOGS 2>/dev/null | /usr/bin/grep --line-buffered -E 'rc=|TAKE|RELEASE|REFUSED|WAITS|FAILED|Traceback|Error|error:|Killed|oom|MemoryError|CUDA error|verified|DONE|queued|START|END rc|attempt|crash|resumed|stop' &
TP=$!
trap 'kill $TP 2>/dev/null' EXIT
while :; do
  for f in "$OUT"/rc/*.rc; do
    [ -f "$f" ] || continue; v=$(cat "$f")
    [ "${RCSEEN[$f]:-}" = "$v" ] || { echo "RC $(basename "$f" .rc) = $v"; RCSEEN[$f]=$v; }
  done
  alive=0
  for u in $UNITS; do
    s=$(systemctl --user is-active "$u" 2>/dev/null); [ "$s" = active ] || [ "$s" = activating ] && alive=1
    [ "${STATE[$u]:-}" = "$s" ] || { echo "UNIT $u $s"; STATE[$u]=$s; }
  done
  [ $alive = 1 ] || { echo "UNITS ENDED: $UNITS"; exit 0; }
  sleep 20
done
