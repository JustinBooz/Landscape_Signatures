#!/usr/bin/env bash
# Google acquisition-mode retry passes (2026-09-30 20:30): reproject_fix exits nonzero while requeued panoramas remain
# (attempts.json, --max-attempts 4); this waits for the first pass's unit, then reruns the identical pass until rc 0 or
# four passes. Then one Panoramax retry (28 failed downloads of the open-source fetch).
set -uo pipefail
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; ACQ=$R/v2_data/biel_acquisition_20260930
export REPROJECT_OUT=/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
LOG=$R/v2_data/logs/biel_reproject_google.log; say(){ echo "[google-retries $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
while systemctl --user is-active --quiet biel-reproject-google2; do sleep 60; done
say "first pass unit ended"
for pass in 2 3 4; do
  say "retry pass $pass"
  ( cd $R/scripts/archive_ingestion && $PY reproject_fix.py --source google --worklist-parquet $ACQ/worklists/google.parquet --google-radius 200 --workers 8 --max-rps 8 --tile-rps 96 --max-attempts 4 >> "$LOG" 2>&1 ); rc=$?
  say "retry pass $pass rc=$rc"; [ $rc -eq 0 ] && break
done
say "google passes finished; panoramax retry"
$PY $R/scripts/corpus_expansion/biel_acquisition/fetch.py --source panoramax >> $R/v2_data/logs/biel_fetch_open_20260930.log 2>&1; say "panoramax retry rc=$?"
