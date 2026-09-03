#!/bin/bash
# Slack heartbeat — detailed per-lane pipeline status (rewritten 2026-06-07 on
# user request: the extraction/chain-era generic messages are obsolete now that
# the V-JEPA chain is done and the work is spread across systemd lanes).
# Every beat reports, PER LANE: current step + how long it has been running,
# the most recent completed steps, parked-state reasons, plus a marker ledger
# and a failure scan. Liveness = systemd unit state + log ground truth, never
# broad pgrep (the 2026-06-06 self-match lesson).
#
# Interval: HEARTBEAT_MIN env (default 30). Single instance via a pidfile.
# Launch: setsid nohup bash _heartbeat.sh >>_heartbeat.out 2>&1 &
set -u
cd "$(dirname "$0")"
source ../.env 2>/dev/null
INT_MIN="${HEARTBEAT_MIN:-30}"
PIDF=_heartbeat.pid

# single instance
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
  echo "heartbeat already running (pid $(cat "$PIDF"))"; exit 0
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 15 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

dur_since(){ # "YYYY-MM-DD HH:MM:SS" -> "3h07m"
  local s d; s=$(date -d "$1" +%s 2>/dev/null) || { echo "?"; return; }
  d=$(( $(date +%s) - s )); printf '%dh%02dm' $((d/3600)) $(((d%3600)/60)); }

# Parse a lane log: emit "ts|step" of the last START that has no matching END.
open_step(){ tail -n 300 "$1" 2>/dev/null | awk '
  /\] START /{step=$4; ts=$1" "$2; gsub(/[\[\]]/,"",ts); open=1}
  /\] END /  {if ($4==step) open=0}
  END{if (open && step!="") print ts"|"step}'; }

recent_done(){ tail -n 300 "$1" 2>/dev/null | grep " END " | grep "rc=0" \
  | tail -n 3 | awk '{printf "%s ", $4}'; }

recent_fails(){ tail -n 120 "$1" 2>/dev/null | grep -E " END .*rc=[1-9]" \
  | tail -n 2 | awk '{printf "%s(%s) ", $4, $5}'; }

waiting_line(){ tail -n 5 "$1" 2>/dev/null | grep -iE "waiting|parked" | tail -1 \
  | sed -E 's/^\[[^]]*\] *//; s/…//; s/^ *//' | cut -c1-90; }

ALERT=0; WARN=0

lane(){ # $1 unit  $2 log  $3 done-marker(or -)  $4 label  $5 expected(y/n)
  local unit=$1 log=$2 marker=$3 label=$4 expected=$5 cur f w d
  if [ "$marker" != "-" ] && [ -f "$marker" ]; then
    echo "• ${label}: ✓ done"; return; fi
  f=$(recent_fails "$log")
  if systemctl --user is-active "$unit" >/dev/null 2>&1; then
    cur=$(open_step "$log")
    if [ -n "$cur" ]; then
      d=$(recent_done "$log")
      echo "• ${label}: ▶ ${cur#*|} ($(dur_since "${cur%|*}"))${d:+ | recent ✓: ${d% }}${f:+ | ⚠ ${f% }}"
      [ -n "$f" ] && WARN=1
    else
      w=$(waiting_line "$log")
      if [ -n "$w" ]; then echo "• ${label}: ⏸ ${w}"
      else d=$(recent_done "$log")
        echo "• ${label}: ▶ between steps${d:+ | recent ✓: ${d% }}${f:+ | ⚠ ${f% }}"
        [ -n "$f" ] && WARN=1
      fi
    fi
  else
    if [ "$expected" = "y" ]; then
      echo "• ${label}: 🚨 unit INACTIVE without its done-marker — needs eyes (${log})"
      ALERT=1
    else
      echo "• ${label}: ✗ not running${f:+ | last ⚠ ${f% }}"
    fi
  fi
}

beat(){
  ALERT=0; WARN=0
  local body markers tag
  body=$(
    lane ws12-tier1          ws12_tier1.log          WS12_TIER1_DONE.marker        "ws12 Tier-1 (s15→s20 ×3)" y
    lane backbone-parity     backbone_parity.log     BACKBONE_PARITY_DONE.marker   "DR-parity (A/B/C)"        y
    lane gap-verdict-refresh gap_verdict_refresh.log GAP_VERDICT_REFRESH_DONE.marker "gap verdict-refresh"    y
    lane persistence-atlas   persistence_atlas.log   -                              "persistence atlas"       n
    lane s07k-gap-axis       s07k_gap_axis.log       S07K_GAP_AXIS_DONE.marker     "s07k gap-null axis"      n
    lane axis-atlas          axis_atlas_lane.log     AXIS_ATLAS_DONE.marker        "axis projectors (VLM)"   y
    lane vlm-prep            vlm_prep_lane.log       VLM_PREP_DONE.marker          "VLM-prep (archetypes)"   y
  )
  markers="done:"
  [ -f VJEPA2_CHAIN_DONE.marker ]      && markers="$markers chain✓"
  [ -f VJEPA2_MST_REPAIR_DONE.marker ] && markers="$markers repair✓"
  [ -f GAP_BATTERY_CERTIFIED.marker ]  && markers="$markers gapV2-cert✓"
  [ -f WS12_TIER1_DONE.marker ]        && markers="$markers ws12✓"
  [ -f BACKBONE_PARITY_DONE.marker ]   && markers="$markers parity✓"
  [ -f GAP_VERDICT_REFRESH_DONE.marker ] && markers="$markers gap-verdict✓"
  [ -f AXIS_ATLAS_DONE.marker ]        && markers="$markers axis✓"
  [ -f VLM_PREP_DONE.marker ]          && markers="$markers vlmprep✓"
  tag=":gear:"; [ "$WARN" -eq 1 ] && tag=":warning:"; [ "$ALERT" -eq 1 ] && tag=":rotating_light:"
  if [ -f WS12_TIER1_DONE.marker ] && [ -f BACKBONE_PARITY_DONE.marker ] \
     && [ -f GAP_VERDICT_REFRESH_DONE.marker ] && [ -f VLM_PREP_DONE.marker ]; then
    tag=":tada:"
    post "${tag} heartbeat $(date '+%H:%M') — ALL LANES COMPLETE.
${body}
${markers}"
    return
  fi
  post "${tag} heartbeat $(date '+%H:%M')
${body}
${markers}"
}

beat                                    # immediate first beat (confirms format)
while true; do
  sleep "$((INT_MIN * 60))"
  beat
done
