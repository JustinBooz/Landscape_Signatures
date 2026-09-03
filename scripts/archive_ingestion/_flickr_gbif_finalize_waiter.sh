#!/usr/bin/env bash
# _flickr_gbif_finalize_waiter.sh — waits for the flickr-harvest + gbif-flora-harvest
# transient units to finish, then folds each jsonl -> deduped parquet with a license/
# tourist-local summary. Durable (survives session end); launched via:
#   systemd-run --user --unit=flickr-gbif-waiter -p ManagedOOMPreference=avoid \
#     /usr/bin/bash .../_flickr_gbif_finalize_waiter.sh
# Idempotent: --finalize just rebuilds the parquet from whatever the harvest wrote, so
# a partial/failed harvest still yields a usable catalogue of what was collected.
set -uo pipefail
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
AI=/home/jubooz/landscape_signatures/scripts/archive_ingestion
LOG=/home/jubooz/landscape_signatures/v2_data/flickr_gbif_waiter.log
say(){ echo "[$(date +%F' '%T)] [harvest-waiter] $*" >> "$LOG"; }

wait_unit(){                                   # $1 = unit; returns when it is no longer active
  while systemctl --user is-active --quiet "$1"; do sleep 60; done
}

say "waiter start (watching flickr-harvest + gbif-flora-harvest)"

wait_unit flickr-harvest
say "flickr-harvest ended (state=$(systemctl --user is-active flickr-harvest 2>/dev/null)); finalizing"
if "$PY" "$AI/flickr_harvest.py" --finalize >> "$LOG" 2>&1; then say "flickr finalize OK"; else say "flickr finalize FAILED"; fi

wait_unit gbif-flora-harvest
say "gbif-flora-harvest ended (state=$(systemctl --user is-active gbif-flora-harvest 2>/dev/null)); finalizing"
if "$PY" "$AI/gbif_flora_harvest.py" --finalize >> "$LOG" 2>&1; then say "gbif finalize OK"; else say "gbif finalize FAILED"; fi

say "WAITER DONE"
