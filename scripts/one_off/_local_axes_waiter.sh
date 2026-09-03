#!/usr/bin/bash
# Sequence-end waiter for the local-axis lane (user 2026-09-02: "queue it at the
# end of the current work sequence"). Fires only when the v2 confirm refill has
# written its completion line AND every unit of the current sequence
# (exp-screen, exp-screen-rev, any v2-confirm-refill*, any sae-match-seq*) is inactive;
# then hands _run_local_axes.sh to the ONE memory-gated queue (need 16G).
set -u
R=/home/jubooz/landscape_signatures
CONF=$R/v2_data/logs/v2_confirm.log
LOG=$R/v2_data/logs/local_axes.log
say() { echo "[local-axes-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed: waiting for refill completion line + sequence units inactive ==="
while :; do
  if /usr/bin/grep -q "REFILL ALL DONE\|REFILL COMPLETE WITH FAILURES" "$CONF"; then
    busy=0
    for u in exp-screen exp-screen-rev; do
      systemctl --user is-active --quiet "$u" && busy=1
    done
    # any refill or match unit — both have been OOM-killed and re-queued under new
    # names today (refill6→7→8→9, sae-match-seq2→3); match by glob, not fixed name
    for g in 'v2-confirm-refill*' 'sae-match-seq*'; do
      systemctl --user list-units --no-legend --state=active "$g" | /usr/bin/grep -q . && busy=1
    done
    [ $busy -eq 0 ] && break
  fi
  sleep 300
done
say "sequence drained; handing to the gated queue (need 16G)"
exec /usr/bin/bash "$R/scripts/one_off/_gated_run.sh" 16 local-axes \
  /usr/bin/bash "$R/scripts/one_off/_run_local_axes.sh"
