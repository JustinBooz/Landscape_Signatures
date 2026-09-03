#!/bin/bash
# Sequenced runner for the texture/architecture recoverability gate.
# Waits until the historic_inference workflow AND the GPU are clear, then runs the
# CPU-only gate (read-only inputs; writes only outputs/flora_arch_gate/). Non-destructive.
set -u
OUTDIR=/home/jubooz/landscape_signatures/graph_pipeline/outputs/flora_arch_gate
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"
echo "[wait $(date '+%F %T')] waiting for historic_inference workflow + GPU compute to clear" >> "$LOG"

clear_count=0
beat=0
while true; do
  busy=0
  pgrep -af 'historic_inference/.venv' >/dev/null 2>&1 && busy=1   # precise: the workflow's venv, not stray cmds
  gpu=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
        | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
  [ "${gpu:-0}" -gt 0 ] && busy=1
  if [ "$busy" -eq 0 ]; then clear_count=$((clear_count+1)); else clear_count=0; fi
  [ "$clear_count" -ge 2 ] && break           # clear for 2 consecutive checks (~4 min)
  beat=$((beat+1))
  [ $((beat % 10)) -eq 0 ] && echo "[wait $(date '+%F %T')] still busy (workflow/gpu)" >> "$LOG"
  sleep 120
done

echo "[run $(date '+%F %T')] clear; starting gate (CPU-only, nice 15)" >> "$LOG"
cd /home/jubooz/landscape_signatures
nice -n 15 conda run --no-capture-output -n baukultur_vpr \
  python bidirectional_model/eval_texture_arch_gate.py >> "$LOG" 2>&1
rc=$?
echo "[done $(date '+%F %T')] gate rc=$rc -> $OUTDIR/gate_report.md" >> "$LOG"
