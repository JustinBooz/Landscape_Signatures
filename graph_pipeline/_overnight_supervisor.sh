#!/bin/bash
# ============================================================================
# SUPERSEDED 2026-06-08 — DO NOT RUN. Replaced by the single strict-sequential
# driver _finish_all_sequential.sh (systemd unit `finish-all`) after the parallel
# self-healing lanes mis-sequenced + crashed on GPU contention. Forensics:
# results_1_audit.md F9; live status: pipeline_run_summary_1.md. Kept for reference.
# ============================================================================
# OVERNIGHT SELF-HEALING SUPERVISOR (2026-06-08). Delivers the two guarantees:
#   (1) ONE GPU job at a time — enforced upstream by the .gpu.lock mutex that every
#       GPU step now acquires (_gpu_run.sh in the deferred lane; `flock` prefix in
#       the rebuild lane; parity/ws12 are serialized by their existing marker gates
#       + s19_gpu's own _wait_vram). This watchdog does NOT schedule GPU work; it
#       only keeps lanes alive so the schedule actually completes overnight.
#   (2) SELF-HEALING — if a lane's transient service dies (crash / OOM-kill / non-
#       zero exit) with its work UNFINISHED (completion marker absent), relaunch it
#       as a fresh transient unit (Restart=on-failure, ManagedOOMPreference=avoid).
#       Every lane script is idempotent / checkpoint-driven, so a relaunch resumes
#       from where it died — it does not restart from scratch.
# Conservative by design: never touches an active/activating/frozen unit; per-lane
# cooldown + max-relaunch cap so a genuinely-broken lane can't crash-loop. Self-
# heals itself via systemd Restart=on-failure on its OWN unit. Exits 0 once every
# guarded lane has reached its done-marker.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
source "$REPO/.env" 2>/dev/null
# user systemd bus access from inside a --user service
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
SI=/usr/bin/systemctl
SR=/usr/bin/systemd-run
MAXR=8          # max relaunches per lane before giving up (manual look)
COOLDOWN=300    # min seconds between relaunches of the same lane
POLL=120

mark(){ echo "[$(date '+%F %T')] $*" | tee -a overnight_supervisor.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

# lane = "service-name:script:done-marker".  done-marker "__result__" => relaunch
# only on a FAILED systemd Result (the lane manages its own clean exit, e.g. the
# archetype 24h watcher).  ws12-pca-yield is a parity-lifetime coordinator => its
# "done" is BACKBONE_PARITY_DONE (after which it's moot; we stop it).
LANES=(
 "backbone-parity:_run_backbone_parity.sh:BACKBONE_PARITY_DONE.marker"
 "ws12-tier1:_run_ws12_after_vjepa.sh:WS12_TIER1_DONE.marker"
 "vjepa2-pca1024-rebuild:_rebuild_vjepa2_pca1024.sh:VJEPA2_PCA1024_REBUILD_DONE.marker"
 "deferred-cpu-reruns:_deferred_cpu_reruns.sh:DEFERRED_CPU_RERUNS_DONE.marker"
 "s07e-restale:_rerun_stale_s07e.sh:S07E_RESTALE_DONE.marker"
 "vlm-caption:_run_vlm_caption.sh:VLM_CHARACTERIZATION_DONE.marker"
 "s20-redo:_run_s20_redo.sh:S20_REDO_DONE.marker"
 "archetype-extract:_run_archetype_extract.sh:__result__"
)
declare -A CNT LAST WARNED

state_of(){ $SI --user is-active "$1.service" 2>/dev/null || echo unknown; }
result_of(){ $SI --user show "$1.service" -p Result 2>/dev/null | cut -d= -f2; }
relaunch(){ local name="$1" script="$2"
  $SI --user stop "$name.service" 2>/dev/null
  $SI --user reset-failed "$name.service" 2>/dev/null
  $SR --user --collect -u "$name" -p Restart=on-failure -p RestartSec=30 \
      -p ManagedOOMPreference=avoid --working-directory="$PIPE" \
      /usr/bin/bash "$PIPE/$script" >/dev/null 2>&1
}

mark "=== overnight supervisor (PID $$) up — guarding ${#LANES[@]} lanes; GPU serialized via .gpu.lock ==="
post ":satellite_antenna: Overnight supervisor up — GPU is single-locked (.gpu.lock); any lane that dies with work left auto-relaunches (resume-from-checkpoint)."

while true; do
  alldone=1
  for entry in "${LANES[@]}"; do
    IFS=: read -r name script marker <<< "$entry"
    [ -f "$PIPE/$script" ] || { mark "WARN: $script missing — skip $name"; continue; }

    # completed?
    if [ "$marker" != "__result__" ] && [ -f "$marker" ]; then
      # ws12-pca-yield is a coordinator: once parity is done it's moot — stop it.
      if [ "$name" = "ws12-pca-yield" ] && [ "$(state_of "$name")" = "active" ]; then
        $SI --user stop "$name.service" 2>/dev/null; mark "$name no longer needed (parity done) — stopped"
      fi
      continue
    fi

    st=$(state_of "$name")
    case "$st" in
      active|activating|reloading) alldone=0; continue ;;   # alive (incl frozen) — leave it
    esac

    # inactive/failed/unknown with work remaining
    if [ "$marker" = "__result__" ]; then
      [ "$(result_of "$name")" = "success" ] && continue   # self-exited cleanly — done
    fi
    alldone=0
    now=$(date +%s); last=${LAST[$name]:-0}; cnt=${CNT[$name]:-0}
    [ $((now - last)) -lt $COOLDOWN ] && continue
    if [ "$cnt" -ge "$MAXR" ]; then
      [ "${WARNED[$name]:-0}" = "1" ] || { mark "$name hit MAXR=$MAXR — giving up (needs a human)"; post ":x: $name failed ${MAXR}x — supervisor giving up. Check ${script%.sh}.log"; WARNED[$name]=1; }
      continue
    fi
    mark "$name is '$st' with work remaining (marker '$marker' absent) — relaunch #$((cnt + 1))/$MAXR"
    relaunch "$name" "$script"
    CNT[$name]=$((cnt + 1)); LAST[$name]=$now
    post ":arrows_counterclockwise: Relaunched *$name* (#$((cnt + 1))/$MAXR) — died with work unfinished; resuming from checkpoint."
  done

  if [ $alldone -eq 1 ]; then
    mark "all guarded lanes complete — supervisor exiting 0"
    post ":checkered_flag: Overnight supervisor: ALL lanes complete (parity, ws12, rebuild, deferred). GPU was never double-booked."
    exit 0
  fi
  sleep $POLL
done
