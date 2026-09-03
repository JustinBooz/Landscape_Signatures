#!/usr/bin/bash
# Waiter: relaunch the (upgraded-recipe) SAE grid when the 26B re-roll frees the GPUs.
set -u
R=/home/jubooz/landscape_signatures
LOG=$R/v2_data/logs/sae_grid.log
while systemctl --user is-active v2-26b-reroll >/dev/null 2>&1; do sleep 60; done
echo "[waiter $(date '+%m-%d %H:%M:%S')] re-roll done — launching upgraded grid" >> "$LOG"
systemctl --user reset-failed v2-sae-grid 2>/dev/null || true
systemd-run --user --unit=v2-sae-grid -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_run_sae_grid.sh
