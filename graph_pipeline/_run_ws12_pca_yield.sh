#!/bin/bash
# ws12 <-> parity bandwidth-yield watcher (2026-06-08, user: the CPU/memory-
# bandwidth overlap between ws12 (s19 geometry) and parity's PCA compression is
# ENORMOUS — sequence it). While parity runs a bandwidth-heavy CPU step, FREEZE the
# whole ws12 cgroup (cgroup freezer via systemctl freeze — atomically stops s19 +
# all its workers, no PID-chasing) so parity's PCA gets the full memory bandwidth;
# THAW the instant parity returns to GPU/quick work. Net: both finish far faster
# than overlapped. The bandwidth-heavy parity steps still pending are the vith
# pca1024 PCA (s03c_pca_extra) and the vjepa2 s07l geometry ceiling — both guarded.
#
# Detection is CGROUP-SCOPED (inspect only processes inside backbone-parity's
# cgroup), NOT a global `pgrep -f` — the latter self-matches any shell command that
# merely contains the pattern text (the 2026-06-06 self-match lesson). On ANY exit
# the ws12 cgroup is THAWED (trap) so a dead watcher never strands ws12 frozen.
set -u
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
source "$REPO/.env" 2>/dev/null
# Units that must YIELD memory bandwidth to parity's heavy CPU steps (s07l; s03c
# is already done). Both run on the CPU freed by moving s19 to the GPU: ws12 (its
# s19 gather/per-unit CPU parts + s15/s16/s20) and the now-decoupled gap-refresh
# (heavy mode-persistence). Phase C (s07e/s07f) is NOT guarded — it runs after
# ws12, by which point gap-refresh has finished, so they don't overlap.
YIELD="ws12-tier1.service gap-verdict-refresh.service"
LOG=ws12_pca_yield.log
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }

ufrozen(){ systemctl --user show "$1" -p FreezerState --value 2>/dev/null | grep -q frozen; }
thaw(){ for u in $YIELD; do ufrozen "$u" && { systemctl --user thaw "$u" 2>/dev/null; mark "THAW $u (safety/exit)"; }; done; }
trap 'thaw' EXIT INT TERM

# True iff a bandwidth-heavy parity step is currently running. Cgroup-scoped: only
# processes actually inside backbone-parity's cgroup are inspected (no self-match).
parity_heavy(){
  local cg procs p cmd
  cg=$(systemctl --user show -p ControlGroup --value backbone-parity.service 2>/dev/null)
  [ -n "$cg" ] || return 1
  procs="/sys/fs/cgroup${cg}/cgroup.procs"
  [ -r "$procs" ] || return 1
  while read -r p; do
    cmd=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)
    case "$cmd" in
      *s03c_pca_extra*|*"run_pipeline.py --only 3"*|*s07l_geometry_concordance*) return 0;;
    esac
  done < "$procs"
  return 1
}

mark "=== parity CPU-yield watcher (PID $$) — guards [$YIELD] vs parity s07l, 10s poll ==="
frozen=0
while :; do
  # parity fully done -> no more bandwidth-heavy parity CPU steps -> exit
  [ -f BACKBONE_PARITY_DONE.marker ] && { thaw; mark "stop — parity complete; exiting"; exit 0; }
  # all guarded units finished -> nothing to protect -> exit
  active=0; for u in $YIELD; do systemctl --user is-active "$u" >/dev/null 2>&1 && active=1; done
  [ $active -eq 0 ] && { thaw; mark "stop — all guarded units inactive; exiting"; exit 0; }
  if parity_heavy; then
    if [ $frozen -eq 0 ]; then
      for u in $YIELD; do systemctl --user is-active "$u" >/dev/null 2>&1 && systemctl --user freeze "$u" 2>/dev/null; done
      frozen=1; mark "FREEZE [$YIELD] — parity bandwidth-heavy CPU step (s07l) running"
      post ":snowflake: ws12 + gap-refresh frozen — parity's s07l ceiling has the memory bandwidth; auto-resume when it returns to GPU."
    fi
  else
    if [ $frozen -eq 1 ]; then
      for u in $YIELD; do ufrozen "$u" && systemctl --user thaw "$u" 2>/dev/null; done
      frozen=0; mark "THAW [$YIELD] — parity CPU window over"
      post ":fire: ws12 + gap-refresh thawed — parity's CPU window over; back to full speed."
    fi
  fi
  sleep 10
done
