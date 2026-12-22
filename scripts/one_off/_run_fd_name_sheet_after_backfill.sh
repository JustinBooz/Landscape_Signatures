#!/usr/bin/env bash
# _run_fd_name_sheet_after_backfill.sh: the FD-76 triangulated name sheet with channel A refreshed on every
# frame-level caption store (user 2026-09-21 ~20:30, "rebuild with caption refresh assuming it is done").
# Waits until the scene caption backfill on the fd_atoms store is complete, then runs
# graph_pipeline/s38d_fd_name_sheet.py through the ONE memory-gated queue (_gated_run.sh), CPU only, nice 10, ionice idle-ish:
#   lint -> battery (8G; only when its marker is stale; refuses peer-pin drift unless FORCE_REPIN=1)
#   -> presence --pool $POOL (20G; primary + the two model-matched presences)
#   -> certify (16G; the wrapper must reproduce FD channel A exactly on the original presence)
#   -> channel-a primary (16G + 1G per 100k caption frames) -> channel-a mm-previous (16G) -> channel-a mm-refreshed (as primary)
#   -> match (8G) -> sheet (8G). Never --dense.
# REQUIRED: POOL=all (every captioned frame, s37's rule) or POOL=current-selection (only the frames in each store's current
#   frames.parquet; drops the fd_atoms captions of abandoned selections). The waiter refuses to start without it.
# "Complete" = ALL of, on two readings POLL_S apart:
#   - fd_atoms/TARGETED_CAPTIONS_DONE.marker newer than T0. T0 defaults to the mtime of fd_atoms/conv_selection.marker: the
#     converged re-selection deleted the previous DONE marker when it wrote conv_selection.marker, so a newer marker belongs
#     to this backfill, and a relaunch (after an abort or a reboot) finds it again. AFTER_EPOCH=<epoch> overrides T0;
#   - fd_atoms/caption_terms_cache.parquet exists and no captions/arm-empty_*.jsonl or arm-empty_*.DONE.json is newer;
#   - a non-empty DONE.json for molmo2, gemma4 and every family that has a caption jsonl;
#   - no caption lane, vLLM server or terms extraction for that store is alive (CAPTION_STORE=<fd_atoms> in the process
#     environment, or the gemma4 5090 driver), and no caption jsonl of the store was written in the last 15 min.
# Webhook posts: start, abort (with the relaunch recipe), done; once each: the DONE marker exists but predates T0; no live
# lane or driver and no new captions for 6 h (DEAD_S); a battery marker (s38d or s38) turned stale.
# Every s38d stage skips work already done for the same inputs, so a relaunch resumes. Logs: v2_data/logs/fd_name_sheet.log
# Launch (the pipeline session launches it; not launched by the workflow that wrote it):
#   systemctl --user reset-failed fd-name-sheet 2>/dev/null
#   systemd-run --user --unit=fd-name-sheet -p ManagedOOMPreference=avoid --setenv=POOL=all \
#     --working-directory=/home/jubooz/landscape_signatures \
#     /usr/bin/bash scripts/one_off/_run_fd_name_sheet_after_backfill.sh
# Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
GP=$REPO/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PYFLAKES=/home/jubooz/anaconda3/envs/dinotxt/bin/pyflakes
GATE=$REPO/scripts/one_off/_gated_run.sh
MOD=s38d_fd_name_sheet.py
STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
MK=$STORE/TARGETED_CAPTIONS_DONE.marker
CACHE=$STORE/caption_terms_cache.parquet
CAP=$GP/outputs_v2_7b/env_axes/FD/capref
LOG=$REPO/v2_data/logs/fd_name_sheet.log
POOL=${POOL:-}
T0=${AFTER_EPOCH:-$(stat -c %Y "$STORE/conv_selection.marker" 2>/dev/null || date +%s)}
POLL_S=${POLL_S:-600}
DEAD_S=${DEAD_S:-21600}
mkdir -p "$REPO/v2_data/logs"
say(){ echo "[fd-name-sheet $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
post(){ [ "${CAPTION_NOTIFY:-1}" != 0 ] || return 0; [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; return 0; }
RELAUNCH="systemctl --user reset-failed fd-name-sheet; systemd-run --user --unit=fd-name-sheet -p ManagedOOMPreference=avoid --setenv=POOL=${POOL:-<all|current-selection>} --working-directory=$REPO /usr/bin/bash scripts/one_off/_run_fd_name_sheet_after_backfill.sh"
die(){ say "ABORT: $1"; say "relaunch after fixing the cause: $RELAUNCH"; post ":x: fd-name-sheet ABORTED: $1 | relaunch: $RELAUNCH"; exit 1; }
mtime(){ stat -c %Y "$1" 2>/dev/null || echo 0; }

case "$POOL" in
  all|current-selection) ;;
  *) die "POOL is not set: all (every captioned frame, s37's rule) or current-selection (only frames in each store's current frames.parquet)" ;;
esac

# 0 (= busy) while any caption lane / vLLM server / terms extraction for the fd_atoms store is alive,
# or while a caption jsonl of the store was written in the last 15 minutes
store_busy(){
  local pid
  for pid in $(pgrep -f 's30_serve_lane\.py|_run_targeted_captions\.sh|_run_gemma4_fd_atoms_5090\.sh|legc_corpus_extract\.py|_serve_vllm\.sh|vllm' 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | /usr/bin/grep -qx "CAPTION_STORE=$STORE"; then return 0; fi
    if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | /usr/bin/grep -q '_run_gemma4_fd_atoms_5090'; then return 0; fi
  done
  [ -n "$(find "$STORE/captions" -maxdepth 1 -name 'arm-empty_*.jsonl' -mmin -15 2>/dev/null)" ] && return 0
  return 1
}
# 0 while the backfill driver itself or any lane for the store is alive (for the dead-upstream alarm only)
upstream_alive(){
  store_busy && return 0
  pgrep -f '_run_scene_backfill_conv\.sh' >/dev/null 2>&1 && return 0
  return 1
}
# 0 when molmo2, gemma4 and every family with a caption jsonl have a non-empty DONE.json
done_ok(){
  local f fam
  for fam in molmo2 gemma4; do [ -s "$STORE/captions/arm-empty_$fam.DONE.json" ] || return 1; done
  for f in "$STORE"/captions/arm-empty_*.jsonl; do
    [ -e "$f" ] || continue
    fam=${f##*/arm-empty_}; fam=${fam%.jsonl}
    [ -s "$STORE/captions/arm-empty_$fam.DONE.json" ] || return 1
  done
  return 0
}
newer_than_cache(){ find "$STORE/captions" -maxdepth 1 \( -name 'arm-empty_*.jsonl' -o -name 'arm-empty_*.DONE.json' \) -newer "$CACHE" 2>/dev/null; }
ready(){
  [ -f "$MK" ] && [ "$(mtime "$MK")" -gt "$T0" ] || return 1
  [ -s "$CACHE" ] || return 1
  [ -z "$(newer_than_cache)" ] || return 1
  done_ok || return 1
  store_busy && return 1
  return 0
}
status(){
  local b=idle d
  store_busy && b=busy
  d=$(cd "$STORE/captions" 2>/dev/null && ls arm-empty_*.DONE.json 2>/dev/null | sed 's/arm-empty_//;s/\.DONE\.json//' | tr '\n' ' ')
  echo "marker $([ -f "$MK" ] && date -d @"$(mtime "$MK")" '+%m-%d %H:%M' || echo absent)$([ -f "$MK" ] && [ "$(mtime "$MK")" -le "$T0" ] && echo ' (older than T0)'), cache $([ -s "$CACHE" ] && date -d @"$(mtime "$CACHE")" '+%m-%d %H:%M' || echo absent), caption files newer than cache: $([ -s "$CACHE" ] && newer_than_cache | wc -l || echo n/a), DONE: ${d:-none}, lanes $b"
}
markers_line(){ ( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 "$PY" "$MOD" status 2>/dev/null ) | /usr/bin/grep '^STATUS' | tail -1; }
certify_summary(){
  "$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print("verdict %s, max |dz| %.3g, poles with z differences %d, poles with a different top-20 %d" % (r["verdict"], r["max_abs_dz"], len(r["poles_z_differ"]), r["n_top20_differ"]))' "$CAP/certify/certify_report.json" 2>/dev/null || echo "no certify report"
}
# one s38d stage through the memory gate; stdout/stderr of the job go to the log
stage(){
  local name=$1 need=$2 settle=$3; shift 3
  local l0; l0=$(wc -l < "$LOG" 2>/dev/null || echo 0)
  say "=== $name (gate ${need}G) ==="
  ( cd "$GP" && SETTLE_S=$settle /usr/bin/bash "$GATE" "$need" "fd-name-sheet-$name" \
      env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 PYTHONUNBUFFERED=1 \
      ionice -c2 -n7 nice -n 10 "$PY" "$MOD" "$@" ) >> "$LOG" 2>&1
  local rc=$?
  say "$name rc=$rc"
  [ $rc -eq 0 ] && return 0
  local why; why=$(tail -n +"$((l0 + 1))" "$LOG" | /usr/bin/grep 'REFUSED' | tail -1)
  [ "$name" = certify ] && die "certify rc=$rc: $(certify_summary)${why:+; $why}"
  die "$name rc=$rc${why:+: $why}"
}

# one-time posts while waiting: a DONE marker that predates T0; a dead upstream (no lane, no driver, no new captions)
alarms(){
  local last
  if [ -z "$P_OLD" ] && [ -f "$MK" ] && [ "$(mtime "$MK")" -le "$T0" ]; then
    say "the fd_atoms DONE marker ($(date -d @"$(mtime "$MK")" '+%m-%d %H:%M')) predates T0 ($(date -d @"$T0" '+%m-%d %H:%M'))"
    post ":warning: fd-name-sheet: the fd_atoms DONE marker predates T0; if it belongs to the finished backfill, relaunch with --setenv=AFTER_EPOCH=<epoch before it>"
    P_OLD=1
  fi
  if [ -z "$P_DEAD" ] && ! upstream_alive && ! { [ -f "$MK" ] && [ "$(mtime "$MK")" -gt "$T0" ]; }; then
    last=$(find "$STORE/captions" -maxdepth 1 -name 'arm-empty_*.jsonl' -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
    if [ $(( $(date +%s) - ${last:-0} )) -gt "$DEAD_S" ]; then
      say "no live caption lane or driver for fd_atoms and no new captions for $((DEAD_S / 3600)) h"
      post ":warning: fd-name-sheet: no live caption lane or driver for the fd_atoms store and no new captions for $((DEAD_S / 3600)) h; the scene backfill may be dead"
      P_DEAD=1
    fi
  fi
}

say "=== fd-name-sheet waiter start (PID $$, pool $POOL): the fd_atoms DONE marker must be newer than $(date -d @"$T0" '+%m-%d %H:%M:%S') (T0) ==="
ML=$(markers_line); say "markers: ${ML:-status unavailable}"
P_STALE=; P_OLD=; P_DEAD=
case "$ML" in *"s38d_marker=valid s38_marker=valid"*) ;; *) post ":warning: fd-name-sheet: a battery marker is stale or unreadable at launch (${ML:-status unavailable}); the run would stop at battery/certify"; P_STALE=1 ;; esac
ok=0; w=0
while :; do
  if ready; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -ge 2 ] && break
  if [ $((w % 3600)) -eq 0 ]; then
    ML=$(markers_line)
    echo "[fd-name-sheet $(date '+%m-%d %H:%M:%S')]   waiting for the scene caption backfill: $(status); ${ML:-status unavailable} (${w}s)" >> "$LOG"
    case "$ML" in *"s38d_marker=valid s38_marker=valid"*) ;; *)
      [ -z "$P_STALE" ] && { post ":warning: fd-name-sheet: a battery marker turned stale (${ML:-status unavailable}); fix before the backfill ends"; P_STALE=1; } ;; esac
  fi
  alarms
  sleep "$POLL_S"; w=$((w + POLL_S))
done
say "scene caption backfill complete: $(status)"
post ":hourglass: fd-name-sheet: fd_atoms captions complete, starting the refreshed channel A (pool $POOL)"

say "=== lint ==="
{ "$PYFLAKES" "$GP/$MOD" && "$PY" -m py_compile "$GP/$MOD"; } >> "$LOG" 2>&1; rc=$?
say "lint rc=$rc"; [ $rc -eq 0 ] || die "lint rc=$rc"
ML=$(markers_line); say "markers: ${ML:-status unavailable}"
case "$ML" in
  *"s38d_marker=valid"*) say "battery marker valid for this code and every pinned peer: battery not re-run" ;;
  *)
    PC=$(printf '%s' "$ML" | sed -n 's/.*peers_changed=\([^ ]*\).*/\1/p')
    if [ -n "$PC" ] && [ "$PC" != none ]; then
      [ "${FORCE_REPIN:-0}" = 1 ] || die "pinned peer functions changed since the battery: $PC. Review the change, then relaunch with --setenv=FORCE_REPIN=1 to re-pin"
      say "FORCE_REPIN=1: re-pinning the changed peers: $PC"
    fi
    stage battery 8 30 battery ;;
esac
stage presence 20 300 presence --pool "$POOL"
ROWS=$("$PY" -c 'import json,sys;print(int(json.load(open(sys.argv[1]))["n_frames"]))' "$CAP/presence_capref_meta.json" 2>/dev/null)
[ -n "$ROWS" ] || die "presence meta unreadable"
say "refreshed presence: $ROWS caption frames (pool $POOL)"
stage certify 16 300 certify
stage channel-a $((16 + ROWS / 100000)) 300 channel-a --arm primary
stage channel-a-mm-previous 16 300 channel-a --arm mm-previous
stage channel-a-mm-refreshed $((16 + ROWS / 100000)) 300 channel-a --arm mm-refreshed
stage match 8 60 match
stage sheet 8 30 sheet
say "=== FD NAME SHEET DONE: $CAP/fd76_name_sheet.md (copy: v2/review_2026-09-21/fd76_name_sheet.md) ==="
post ":white_check_mark: fd-name-sheet DONE: FD-76 triangulated name sheet with refreshed channel A ($ROWS caption frames, pool $POOL) and the model-matched arm"
