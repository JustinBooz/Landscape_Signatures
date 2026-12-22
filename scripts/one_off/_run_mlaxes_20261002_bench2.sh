#!/usr/bin/env bash
# Multilevel axes, segment "bench2" (2026-10-02 17:00): the on-card smoke, the known-answer check on the card (rerun: model.py
# changed at 16:28) and the production benchmark (never ran: the 15:35 crash came before it). Takes ONE card through
# _gpu_slot.sh any (prefers card 1, 10 idle minutes), host side fenced to cores 18-23 with 2 threads (the spectra hold cores
# 0-7,16,17). Launch: systemd-run --user --unit mlaxes-20261002-bench2 -p ManagedOOMPreference=avoid \
#   --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_bench2.sh
set -u
R=/home/jubooz/landscape_signatures; GEN=${GEN:-mlaxes_20261002}
LOG=$R/v2_data/logs/${GEN}_bench.log
echo "[bench2 $GEN $(date '+%m-%d %H:%M:%S')] requesting one card (any) through _gpu_slot.sh" | tee -a "$LOG"
GEN=$GEN taskset -c 18-23 bash $R/scripts/one_off/_gpu_slot.sh any "mlaxes-$GEN-bench2" bash $R/scripts/one_off/_run_mlaxes_20261002_bench2_gpu.sh
rc=$?; echo "[bench2 $GEN $(date '+%m-%d %H:%M:%S')] GPU part rc=$rc (card released)" | tee -a "$LOG"; exit $rc
