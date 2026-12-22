#!/usr/bin/env bash
# _gpu_slot.sh <card|any> <name> <command...>
# GPU ownership for the multilevel-axes lane (mlaxes_20261002; contract "Queue and GPU use"; DECISIONS 2026-10-02 11:32
# reading, applied to Biel S1b after S1 was voided at 10:56). A card is taken only when
#   1. every Biel S1b arm assigned to it has written its S1_RC (card 0: arm D; card 1: arms B, C, A), and
#   2. it has had no compute process for IDLE_MIN (10) consecutive minutes (Biel's post-hoc stages keep it busy), and
#   3. the flock on v2_data/gpu_locks/card<N>.lock is free.
# The ten idle minutes are counted from this script's own first observation of the card idle.
# The owner record card<N>.owner.json {unit, pid, lane, name, since, cmd} is written while the command runs, with
# CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<N>; on exit it is removed and the lock released; the command's rc is
# propagated. 'any' takes whichever card satisfies all three first. Biel jobs do not use this lock: the idle test is what
# protects them, and the owner record is what tells them the card is held.
set -u
WANT=$1; NAME=$2; shift 2
R=/home/jubooz/landscape_signatures
LOCKS=$R/v2_data/gpu_locks; mkdir -p "$LOCKS"
LOG=$R/v2_data/logs/mlaxes_20261002_gpu_slot.log
PM=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
IDLE_MIN=${IDLE_MIN:-10}; POLL=${POLL:-30}
say(){ echo "[gpu-slot $NAME $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
release_files(){ # Biel S1b arms per card (registration Addendum 4a; _run_s1b_corrected_convergence.sh)
  case $1 in 0) echo "$PM/s1b_biel_D_20261002/S1_RC";; 1) echo "$PM/s1b_biel_B_20261002/S1_RC $PM/s1b_biel_C_20261002/S1_RC $PM/s1b_biel_A_20261002/S1_RC";; esac; }
released(){ local f; for f in $(release_files "$1"); do [ -f "$f" ] || return 1; done; return 0; }
bus(){ nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' -v i="$1" '$1==i{print $2}'; }
busy(){ nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader 2>/dev/null | /usr/bin/grep -qi "$(bus "$1")"; }
# 'any' prefers card 1 (the 4090: not the display card, and the tighter card for memory), then card 0 (the 5090).
case $WANT in any) CARDS="1 0";; 0|1) CARDS=$WANT;; *) echo "card must be 0, 1 or any"; exit 64;; esac
declare -A IDLE_SINCE
say "waiting for a card in {$CARDS}: S1b release files, ${IDLE_MIN} min idle, free lock"
while :; do
  now=$(date +%s)
  for c in $CARDS; do
    if ! released "$c"; then IDLE_SINCE[$c]=""; continue; fi
    if busy "$c"; then IDLE_SINCE[$c]=""; continue; fi
    [ -n "${IDLE_SINCE[$c]:-}" ] || { IDLE_SINCE[$c]=$now; say "card $c released and idle; idle clock started"; }
    [ $((now - IDLE_SINCE[$c])) -ge $((IDLE_MIN * 60)) ] || continue
    exec {LFD}>"$LOCKS/card$c.lock"
    if flock -n "$LFD"; then
      busy "$c" && { flock -u "$LFD"; exec {LFD}>&-; IDLE_SINCE[$c]=""; continue; }   # re-check inside the lock
      OWNER=$LOCKS/card$c.owner.json
      printf '{"lane":"mlaxes_20261002","name":"%s","unit":"%s","pid":%s,"card":%s,"since":"%s","cmd":"%s"}\n' \
        "$NAME" "${MLAXES_UNIT:-}" "$$" "$c" "$(date '+%Y-%m-%d %H:%M:%S')" "$(echo "$*" | sed 's/"/\\"/g')" > "$OWNER"
      say "TAKE card $c ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$c")): $*"
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$c PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MLAXES_CARD=$c "$@"
      rc=$?
      rm -f "$OWNER"; flock -u "$LFD"; exec {LFD}>&-
      say "RELEASE card $c rc=$rc"
      exit $rc
    fi
    exec {LFD}>&-
  done
  sleep "$POLL"
done
