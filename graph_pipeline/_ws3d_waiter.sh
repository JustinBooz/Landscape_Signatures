#!/bin/bash
# WS3d waiter (2026-07-07): arm NOW, launch the WS3d causal-ablation battery
# (unit ws3d-causal -> _run_ws3d.sh) only when the bidirectional-model chain is
# FULLY done. The queue holder is any active user unit matching bidir-*
# (bidir-resume-watcher — active right now, by design — then bidir-vtexture ->
# bidir-varch -> bidir-phase5), plus the user's historic-inference run and
# Blender animations, plus any GPU compute app besides gnome-remote-desktop.
#
# Fire condition: EITHER the override file outputs/ws3d/.ws3d_go exists, OR all
# of the above are quiet for 20 CONSECUTIVE 60-s checks (a 20-minute quiet
# window; any blocker resets the counter). Transient systemctl/nvidia-smi
# failures count as "not quiet" — the waiter never crashes on them and never
# fires on an unknown state.
#
# Arm (orchestrator):
#   systemd-run --user --unit=ws3d-waiter \
#     -p Restart=on-failure -p RestartSec=60 -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_ws3d_waiter.sh
set -u
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
OUT=$PIPE/outputs/ws3d
GO=$OUT/.ws3d_go
DONE=$OUT/WS3D_DONE.marker
DRIVER=$PIPE/_run_ws3d.sh
mkdir -p "$OUT"
exec >>"$OUT/ws3d_waiter.log" 2>&1

# /usr/bin/grep pinned everywhere: the interactive profile aliases grep to
# ugrep, whose -q/-c exit semantics differ on empty input.
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
log(){ echo "[$(date '+%F %T')] $*"; }
notify(){ log "$1"
  [ -n "${WEBHOOK_URL:-}" ] || return 0
  local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":"[ws3d-waiter] "+sys.argv[1]}))' "$1")
  [ -n "$p" ] || return 0
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1
  return 0; }

# --- blockers (each returns 0 = BUSY; command failure => busy, never crash;
# --- decisions are variable-emptiness tests, never rc-of-grep on empty input) -
bidir_units_busy(){ local out rc
  out=$(systemctl --user list-units 'bidir-*' --state=active,activating --plain --no-legend 2>/dev/null); rc=$?
  [ $rc -ne 0 ] && return 0                    # systemctl hiccup -> not quiet
  [ -n "${out//[[:space:]]/}" ]; }
historic_running(){ local out
  out=$(pgrep -af 'historic_inference/.venv' 2>/dev/null | /usr/bin/grep -v pgrep)
  [ -n "${out//[[:space:]]/}" ]; }
blender_running(){ local out
  pgrep -x blender >/dev/null 2>&1 && return 0
  out=$(pgrep -af '/snap/blender' 2>/dev/null | /usr/bin/grep -v pgrep)
  [ -n "${out//[[:space:]]/}" ]; }
gpu_busy(){ local out rc
  out=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null); rc=$?
  [ $rc -ne 0 ] && return 0                    # nvidia-smi hiccup -> not quiet
  out=$(printf '%s\n' "$out" | /usr/bin/grep -vi gnome-remote-desktop)
  [ -n "${out//[[:space:]]/}" ]; }
blockers(){ local b=""
  bidir_units_busy && b="$b bidir-unit"
  historic_running && b="$b historic-inference"
  blender_running && b="$b blender"
  gpu_busy && b="$b gpu-compute"
  printf '%s' "$b"; }

launch(){ local reason="$1" st rc
  st=$(systemctl --user is-active ws3d-causal.service 2>/dev/null)
  case "${st:-}" in active|activating|reloading)
    notify "ws3d-causal already ${st} — not launching again (trigger was: $reason); waiter exiting"
    exit 0;;
  esac
  [ -f "$DONE" ] && { notify "WS3D_DONE.marker present — battery already complete; not launching; waiter exiting"; exit 0; }
  notify "launching ws3d-causal ($reason)"
  systemctl --user reset-failed ws3d-causal.service 2>/dev/null || true
  systemd-run --user --unit=ws3d-causal \
    --working-directory="$PIPE" \
    -p Restart=on-failure -p RestartSec=60 \
    -p StartLimitIntervalSec=3600 -p StartLimitBurst=4 \
    -p ManagedOOMPreference=avoid \
    /usr/bin/bash "$DRIVER"
  rc=$?
  if [ $rc -eq 0 ]; then
    notify "ws3d-causal unit started — battery running (log: graph_pipeline/outputs/ws3d/ws3d_driver.log); waiter exiting"
    exit 0
  fi
  notify "FAILED to systemd-run ws3d-causal (rc=$rc) — waiter exiting 1 (re-arm or launch _run_ws3d.sh manually)"
  exit 1; }

# --- arm-time guards ---------------------------------------------------------
if [ -f "$DONE" ]; then
  notify "WS3D_DONE.marker already present — nothing queued; waiter exiting"
  exit 0
fi
st=$(systemctl --user is-active ws3d-causal.service 2>/dev/null)
case "${st:-}" in active|activating|reloading)
  notify "ws3d-causal already ${st} — waiter not needed; exiting"
  exit 0;;
esac

notify "armed: WS3d battery queued behind the bidirectional-model chain (bidir-* units incl. bidir-resume-watcher, historic inference, blender, GPU compute must all be quiet for 20 min; override: touch graph_pipeline/outputs/ws3d/.ws3d_go)"

# --- main loop: 60-s checks, 20-consecutive quiet window ---------------------
cc=0; it=0; last_blockers="<init>"
while true; do
  it=$((it + 1))
  [ -f "$GO" ] && launch "operator override .ws3d_go"
  b=$(blockers)
  if [ -z "$b" ]; then
    cc=$((cc + 1))
    [ "$cc" -eq 1 ] && log "quiet streak started (need 20 consecutive 60-s checks)"
    [ "$cc" -ge 20 ] && launch "bidir chain done + workloads quiet for 20 min"
  else
    [ "$cc" -gt 0 ] && log "quiet streak reset at $cc/20 by:$b"
    cc=0
  fi
  if [ "$b" != "$last_blockers" ]; then
    log "blockers now:${b:- none} (streak $cc/20)"
    last_blockers="$b"
  fi
  [ $((it % 10080)) -eq 0 ] && notify "still queued behind bidir chain ($((it / 1440)) days armed; current blockers:${b:- none})"
  sleep 60
done
