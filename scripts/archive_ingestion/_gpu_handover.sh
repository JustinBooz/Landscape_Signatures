#!/usr/bin/bash
# GPU handover (user, 2026-08-14): when gemma4 completes on the 5090,
# move qwen35 4090->5090 (append-only resume, no work lost) and start the
# molmo2 third-family lane on the 4090.
set -u
R=/home/jubooz/landscape_signatures
C=$R/v2_data/caption_campaign/captions
LOG=$R/v2_data/logs/gpu_handover.log
say() { echo "[handover $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "waiting for gemma4 DONE"
while [ ! -f "$C/arm-empty_gemma4.DONE.json" ]; do sleep 300; done
say "gemma4 complete — moving qwen35 to 5090, starting molmo2 on 4090"
systemctl --user stop camp-gen-qwen35
sleep 20
systemctl --user reset-failed camp-gen-qwen35 2>/dev/null
systemd-run --user --unit=camp-gen-qwen35 -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_campaign_gen.sh qwen35 0
systemd-run --user --unit=camp-gen-molmo2 -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_campaign_gen.sh molmo2 1
say "handover done: qwen35@5090, molmo2@4090"
