#!/bin/bash
# FD close-out chain (takeover session, 2026-09-15): once the molmo2 half of the lineage-atom caption pass has landed and
# the caption driver has rebuilt the store's terms cache (+ re-touched TARGETED_CAPTIONS_DONE.marker), run
#   1. s39 lineage atoms: terms + report FORCED on the enlarged caption union (regional_atoms + fd_atoms stores), montages;
#   2. s47 region profiles, frame FD, persistent lineages (words channel now includes the atom-pass captions).
# Both through the memory gate. Never blocks on a unit's END line: the store's artifacts are the signal.
REPO=/home/jubooz/landscape_signatures; STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
LOG=$REPO/v2_data/logs/fd_closeout_chain.log; say() { echo "[fd-closeout $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
say "waiting for molmo2 DONE + terms cache rebuild in $STORE"
while :; do
  D=$STORE/captions/arm-empty_molmo2.DONE.json; M=$STORE/TARGETED_CAPTIONS_DONE.marker; C=$STORE/caption_terms_cache.parquet
  if [ -f "$D" ] && [ -f "$M" ] && [ -s "$C" ] && [ "$C" -nt "$D" ] && [ "$M" -nt "$D" ]; then break; fi
  if ! systemctl --user is-active --quiet captions-fd-atoms-molmo2-r2 && [ ! -f "$D" ]; then
    say "FAIL: molmo2 unit inactive without its DONE.json — chain not started"; exit 1
  fi
  sleep 300
done
say "store complete (molmo2 DONE + cache rebuilt) — step 1: s39 lineage terms/report forced"
cd "$REPO" && env S39_FD_FORCE_TERMS=1 /usr/bin/bash scripts/one_off/_gated_run.sh 30 s39-fd-terms /usr/bin/bash scripts/one_off/_run_s39_fd_lineages.sh; rc=$?
say "step 1 END rc=$rc"; [ $rc -ne 0 ] && exit $rc
say "step 2: s47 profiles --frame FD --persistent"
/usr/bin/bash scripts/one_off/_gated_run.sh 20 s47-profiles-fd4 /usr/bin/bash -c "cd $REPO/graph_pipeline && nice -n 10 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python s47_region_profiles.py --frame FD --persistent >> $REPO/v2_data/logs/s47_region_profiles.log 2>&1"; rc=$?
say "step 2 END rc=$rc"; say "FD_CLOSEOUT_CHAIN_END rc=$rc"; exit $rc
