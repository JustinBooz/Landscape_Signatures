#!/usr/bin/env bash
# ===========================================================================
# monitor_slack.sh — INDEPENDENT watchdog for the resume_full run. Decoupled from
# resume_full (separate process), so it catches resume_full itself crashing/being
# killed — not just hangs inside it. Pushes Slack updates and exits (→ a harness
# notification too) on completion / stall / crash.
#
# Coverage layers (all caught while the host is UP):
#   * phase milestones  -> Slack as they happen
#   * heartbeat         -> Slack every HEARTBEAT_MIN minutes
#   * STALL  (log idle > STALL_MIN while alive)      -> Slack alert + exit
#   * CRASH  (process gone with no completion marker) -> Slack alert + exit
#   * DONE   (completion/FAILED marker in the log)    -> Slack + exit
# Residual blind spot: a full host REBOOT kills this too (no software survives it).
# ===========================================================================
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
LOG=$REPO/cleanrun_resume_full.log
NOTIFY="conda run --no-capture-output -n baukultur_vpr python $REPO/scripts/one_off/notify.py"
PROC_PAT="resume_full.sh"
STALL_MIN=${STALL_MIN:-60}
HEARTBEAT_MIN=${HEARTBEAT_MIN:-15}

slack() { $NOTIFY "$1" "$2" >/dev/null 2>&1 || true; }
status() { grep -hE "\[resume |\[finish " "$LOG" 2>/dev/null | tail -1; }
major()  { grep -hE "FINISHING|FULLY FINISHED|Leiden DONE|native1280\] s0|launching finish_pipeline|ALL DONE|FAILED|STALL" "$LOG" 2>/dev/null | tail -1; }
gpu()    { nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' '; }
outs()   { echo "n4096 softmix:$(ls $REPO/graph_pipeline/outputs/softmix_pointwise_native4096.parquet 2>/dev/null | wc -l) | n1280 leiden:$(ls $REPO/graph_pipeline/outputs_vith16plus/leiden_native1280_*.npy 2>/dev/null | wc -l)/13 | n1280 softmix:$(ls $REPO/graph_pipeline/outputs_vith16plus/softmix_pointwise_native1280.parquet 2>/dev/null | wc -l)"; }

slack "🟢 Pipeline monitor armed" "Independent watchdog on resume_full. Heartbeats ~${HEARTBEAT_MIN}m; alerts on stall(${STALL_MIN}m)/crash/done.
$(status)
$(outs)"

last_mt=$(stat -c %Y "$LOG" 2>/dev/null || echo 0); lp=$(date +%s); hb=$(date +%s); prev_major=""
while true; do
  sleep 60
  # DONE / terminal marker
  if grep -qE "RESULT: resume_full exited|ALL DONE — both backbones|RESULT: STALL" "$LOG" 2>/dev/null; then
    slack "🏁 Pipeline FINISHED" "$(grep -hE 'RESULT:|ALL DONE|FULLY FINISHED|FAILED' "$LOG" | tail -3)
$(outs) | GPU $(gpu)"
    echo "terminal marker"; break
  fi
  # CRASH: process gone with no completion marker
  if ! pgrep -f "$PROC_PAT" >/dev/null 2>&1; then
    slack "⚠️ Pipeline process DIED" "resume_full.sh is gone with NO completion marker — crash/kill/reboot.
last: $(status)
$(outs) | GPU $(gpu)"
    echo "process gone, no marker"; break
  fi
  # phase milestone -> immediate Slack
  cm=$(major)
  if [ -n "$cm" ] && [ "$cm" != "$prev_major" ]; then
    prev_major=$cm
    slack "▶️ $(echo "$cm" | sed -E 's/^\[[a-z]+ [0-9: -]+\] //')" "$(outs) | GPU $(gpu)"
  fi
  # STALL
  mt=$(stat -c %Y "$LOG" 2>/dev/null || echo 0)
  [ "$mt" -gt "$last_mt" ] && { last_mt=$mt; lp=$(date +%s); }
  idle=$(( ($(date +%s) - lp) / 60 ))
  if [ "$idle" -ge "$STALL_MIN" ]; then
    slack "🛑 Pipeline STALL warning" "Log idle ${idle}m (>${STALL_MIN}m) while process alive — may be a long silent step (e.g. scipy MST) or a real hang. Watching continues.
last: $(status)
GPU $(gpu)"
    lp=$(date +%s)   # re-arm: alert again only after another STALL_MIN of silence
  fi
  # heartbeat
  if [ $(( $(date +%s) - hb )) -ge $((HEARTBEAT_MIN * 60)) ]; then
    hb=$(date +%s)
    slack "💓 Pipeline heartbeat" "running. $(status)
$(outs) | GPU $(gpu)"
  fi
done
echo "[monitor] exit $(date '+%F %T')"
