#!/usr/bin/env bash
# waits for the lineage caption floor pass, then runs the lineage-specific ATOM pass (N=300, multi-sequence atoms first).
REPO=/home/jubooz/landscape_signatures; LOG=$REPO/v2_data/logs/targeted_captions.log
while systemctl --user is-active --quiet captions-fd-lineages; do sleep 120; done
echo "[fd-atoms-waiter $(date '+%m-%d %H:%M:%S')] lineage pass ended — starting the atom pass" >> "$LOG"
exec env CAPTION_STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms MODELS='molmo2 gemma4' /usr/bin/bash $REPO/scripts/one_off/_run_targeted_captions.sh
