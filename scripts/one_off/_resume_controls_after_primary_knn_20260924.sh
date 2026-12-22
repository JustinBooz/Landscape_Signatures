#!/usr/bin/env bash
# Resume the two control batteries on the 4090 once the primary's kNN k-lists exist (memory pressure: the primary's kNN holds ~50 GB;
# three kills on 2026-09-24 morning). Waits, then relaunches `iso-controls` (rec then lo, reduced batteries, resumable per shard).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
L=$REPO/v2_data/logs/iso_sequencer_20260924.log
say(){ echo "[resume-controls $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
until [ -s "$REPO/graph_pipeline/outputs_v2_vitl_iso/neighbors_k200_native1024.npy" ] && [ -s "$REPO/graph_pipeline/outputs_v2_vitl_iso/neighbors_k50_native1024.npy" ]; do sleep 180; done
sleep 120
say "primary k-lists present; resuming the controls on the 4090"
systemctl --user reset-failed iso-controls iso-geom-rec iso-geom-lo 2>/dev/null
systemd-run --user --unit=iso-controls -p ManagedOOMPreference=avoid --working-directory="$REPO" /usr/bin/bash scripts/one_off/_run_iso_controls_gpu1_20260924.sh >>"$L" 2>&1; say "launched iso-controls"
